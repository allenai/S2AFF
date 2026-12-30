"""Listwise mmBERT and Qwen3 scoring with the same packing path in training and serving."""

from __future__ import annotations

import logging
import os
import random
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from . import CARD_TOKENS, LIST_SIZES, adapters, qcards
from ._batching import fixed_batches
from ._fixed import KernelError
from ._packed import Batch
from .io import Row, candidates
from .serving import _EncoderGraphs

if TYPE_CHECKING:
    from ._fixed import FusedQwen
    from ._packed import PackedQwen, PackedReader

_LOG = logging.getLogger(__name__)
MMBERT = "base"
QWEN = "qwen3-1.7b"
BODY_CACHE = 65536
# Fast-mode mmBERT packs the first rows of a large request while the GPU scores them.
OVERLAP_ROWS, OVERLAP_MIN = 128, 160


def sample_ids(row: Row, rng: random.Random, list_sizes: Sequence[int] = LIST_SIZES) -> list[str]:
    """Keep all positives by replacing the lowest-ranked negatives before shuffling."""
    required = row["required"]
    sizes = [k for k in list_sizes if k >= len(required)]
    if not sizes:
        ids = required.copy()
        rng.shuffle(ids)
        return ids
    k = rng.choice(sizes)
    ids = row["candidates"][:k]
    for rid in required:
        if rid not in ids:
            pos = next((j for j in reversed(range(k)) if ids[j] not in required + row["optional"]), None)
            if pos is None:
                pos = next(j for j in reversed(range(k)) if ids[j] not in required)
            ids[pos] = rid
    rng.shuffle(ids)
    return ids


@dataclass
class ListInput:
    """One packed list with readout positions, training targets and an optional S2 row weight."""

    index: int
    tokens: list[int]
    ends: list[int]
    targets: list[int]
    weights: list[int]
    sample_weight: float = 1.0


class Builder:
    """Pre-tokenize position markers and relationship tags once per reader."""

    def __init__(
        self,
        model: str,
        tokenizer: PreTrainedTokenizerBase,
        table: qcards.Table,
        *,
        card_tokens: int = CARD_TOKENS,
        bidir: bool = False,
    ) -> None:
        if model not in (MMBERT, QWEN):
            raise ValueError("Unknown reader")
        self.model = model
        self.table = table
        self.card_tokens = card_tokens
        self.bidir = bidir
        self.pad = tokenizer.pad_token_id
        self.cls = tokenizer.cls_token_id
        if self.cls is None:
            self.cls = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        self.sep = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        if None in (self.pad, self.cls, self.sep):
            raise ValueError("Missing reader boundary tokens")
        self.tok = tokenizer.backend_tokenizer
        self.tok.no_padding()
        self.tok.no_truncation()
        if tokenizer.sep_token_id is None:
            self.tok.encode_special_tokens = True
        positions = range(1, max(LIST_SIZES) + 1)
        self.marks = self.encode([f"[{j}]" for j in positions])
        keys = [(w, k) for w in sorted(qcards.TAG_WORDS.values()) for k in positions]
        self.tags = dict(zip(keys, self.encode([f" | {w} [{k}]" for w, k in keys]), strict=True))
        # Many card bodies do not depend on the query. Tokenizing a string alone or in a
        # batch gives the same IDs, so truncated bodies are cached across requests.
        self._bodies: dict[str, array[int]] = {}

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Encode without adding implicit special tokens."""
        return [
            item.ids
            for i in range(0, len(texts), 2048)
            for item in self.tok.encode_batch_fast(texts[i : i + 2048], add_special_tokens=False)
        ]

    def bodies(self, texts: list[str]) -> list[array[int]]:
        """Truncated card body tokens, from a bounded cache that is cleared when full."""
        cache = self._bodies
        found = [cache.get(text) for text in texts]
        missing = list(dict.fromkeys(t for t, got in zip(texts, found, strict=True) if got is None))
        if missing:
            if len(cache) + len(missing) > BODY_CACHE:
                cache.clear()
            new = {t: array("i", seq[: self.card_tokens]) for t, seq in zip(missing, self.encode(missing), strict=True)}
            if len(new) <= BODY_CACHE:
                cache.update(new)
            found = [new[t] if got is None else got for t, got in zip(texts, found, strict=True)]
        return cast("list[array[int]]", found)

    def same_inputs(self, other: Builder) -> bool:
        """True when both builders produce identical packed inputs for every row."""
        return self is other or (
            self.model == other.model
            and self.table is other.table
            and self.card_tokens == other.card_tokens
            and self.bidir == other.bidir
            and (self.pad, self.cls, self.sep) == (other.pad, other.cls, other.sep)
            and self.tok.encode_special_tokens == other.tok.encode_special_tokens
            and self.marks == other.marks
            and self.tags == other.tags
            and self.tok.to_str() == other.tok.to_str()
        )


class Inputs:
    """Cache query-dependent bodies. List order and relationship tags remain dynamic."""

    def __init__(self, builder: Builder, rows: list[Row], cards: dict[tuple[str, str], str] | None = None) -> None:
        """Optionally share ``cards``, card body text keyed by (string, ROR ID), between readers."""
        self.builder = builder
        self.rows = rows
        self.prefixes = [[builder.cls, *s, builder.sep] for s in builder.encode([r["string"] for r in rows])]
        if cards is None:
            cards = {}
        index: dict[str, int] = {}
        self.bodies: list[dict[str, int]] = []
        for r in rows:
            ids = candidates(r)
            if max(len(ids), len(r.get("required", []))) > max(LIST_SIZES):
                raise ValueError("Reader capacity exceeded")
            text = r["string"]
            q = None
            positions = {}
            for rid in dict.fromkeys(ids + r.get("required", [])):
                body = cards.get((text, rid))
                if body is None:
                    if q is None:
                        q = qcards.Query(text)
                    body = cards[text, rid] = builder.table.body(rid, q)
                positions[rid] = index.setdefault(body, len(index))
            self.bodies.append(positions)
        self.body_tokens: Sequence[Sequence[int]] = builder.bodies(list(index))

    def pack(self, i: int, rng: random.Random | None = None) -> ListInput:
        """Truncate only the card body, preserving all tags and trailing answer slots."""
        r = self.rows[i]
        ids = r["candidates"] if rng is None else sample_ids(r, rng)
        b = self.builder
        tokens = self.prefixes[i].copy()
        ends = []
        card_end = b.model == MMBERT or b.bidir
        for j, (rid, tags) in enumerate(zip(ids, b.table.tags(ids), strict=True)):
            tokens.extend(b.marks[j])
            tokens.extend(self.body_tokens[self.bodies[i][rid]])
            for tag in tags:
                tokens.extend(b.tags[tag])
            tokens.append(b.sep)
            if card_end:
                ends.append(len(tokens) - 1)
        if not card_end:
            for label in b.marks[: len(ids)]:
                tokens.extend(label)
                tokens.append(b.sep)
                ends.append(len(tokens) - 1)
        targets = [int(c in r.get("required", ())) for c in ids]
        weights = [0 if c in r.get("optional", ()) else 2 if c in r.get("former", ()) else 1 for c in ids]
        return ListInput(i, tokens, ends, targets, weights, r.get("_sample_weight", 1.0))


def batches(inputs: Inputs, budget: int, size: int, rng: random.Random | None = None) -> list[list[ListInput]]:
    """Bucket by actual token length, then randomize microbatch order for training."""
    items = [inputs.pack(i, rng) for i in range(len(inputs.rows))]
    items.sort(key=lambda item: len(item.tokens))
    result = []
    batch = []
    for item in items:
        if batch and (len(batch) == size or (len(batch) + 1) * len(item.tokens) > budget):
            result.append(batch)
            batch = []
        batch.append(item)
    if batch:
        result.append(batch)
    if rng:
        rng.shuffle(result)
    return result


def steps(groups: list[list[ListInput]], lists: int) -> Iterator[list[list[ListInput]]]:
    """Split microbatches at exact optimizer boundaries."""
    step = []
    left = lists
    for batch in groups:
        while batch:
            part, batch = batch[:left], batch[left:]
            step.append(part)
            left -= len(part)
            if not left:
                yield step
                step = []
                left = lists
    if step:
        yield step


class Reader(nn.Module):
    """A single fp32 binary head over the selected token states of one backbone."""

    def __init__(self, encoder: nn.Module, hidden_size: int, pad: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, 1)
        self.pad = pad
        self.amp_dtype = torch.bfloat16
        self.bidir = False

    def forward(self, batch: list[ListInput]) -> Tensor:
        """Return a flat vector of logits in row order then candidate order."""
        width = (max(len(x.tokens) for x in batch) + 7) // 8 * 8
        return self._logits(batch, width)

    def _logits(self, batch: list[ListInput], width: int, graphs: _EncoderGraphs | None = None) -> Tensor:
        return self._run(self._tensors(batch, width), graphs)

    def _tensors(self, batch: list[ListInput], width: int) -> _Tensors:
        """Upload padded token IDs, the attention mask and flat readout offsets."""
        lengths = np.array([len(x.tokens) for x in batch])
        ids = np.full((len(batch), width), self.pad, dtype=np.int64)
        for i, x in enumerate(batch):
            ids[i, : len(x.tokens)] = x.tokens
        mask = np.arange(width) < lengths[:, None]
        device = self.head.weight.device
        offsets = np.array([i * width + j for i, x in enumerate(batch) for j in x.ends], dtype=np.int64)
        positions = torch.from_numpy(offsets).to(device, non_blocking=True)
        tokens = torch.from_numpy(ids).to(device, non_blocking=True)
        attention = torch.from_numpy(mask).to(device, non_blocking=True)
        return _Tensors(tokens, attention, positions, bool(lengths[0] < width))

    def _run(self, inputs: _Tensors, graphs: _EncoderGraphs | None = None, fused: FusedQwen | None = None) -> Tensor:
        """Head logits. ``fused`` is fast mode's eager Qwen forward for the graph shapes."""
        tokens, attention, positions = inputs.tokens, inputs.attention, inputs.positions
        device = positions.device
        hidden = None
        if graphs is not None and not self.training and inputs.padded:
            hidden = graphs.replay(self.encoder, tokens, attention)
        if (
            hidden is None
            and fused is not None
            and not self.training
            and inputs.padded
            and (tokens.shape[0], tokens.shape[1]) in fused.shapes
            and fused.valid()
        ):
            # Without graphs, or after a graph miss, run the same fused function on the same shapes.
            try:
                hidden = fused(tokens, attention)
            except KernelError as error:
                # ``fused`` is now invalid, so later calls go straight to the reference encoder.
                _LOG.warning("Fused Qwen kernels failed, using the reference encoder (%s)", error)
        if hidden is None:
            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.training and device.type == "cuda"):
                if self.bidir:
                    bsz, seqlen = attention.shape
                    mask_4d = attention[:, None, None, :].expand(bsz, 1, seqlen, seqlen)
                    hidden = self.encoder(
                        input_ids=tokens, attention_mask={"full_attention": mask_4d}
                    ).last_hidden_state
                else:
                    hidden = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        return self.head(hidden.flatten(0, 1).index_select(0, positions).float()).flatten()

    @classmethod
    def load(
        cls,
        model: str,
        base: Path,
        table: qcards.Table,
        checkpoint: Path | None = None,
        *,
        merge: bool = True,
        card_tokens: int = CARD_TOKENS,
    ) -> tuple[Reader, Builder]:
        """Load a local base for training, a plain checkpoint or a verified Qwen adapter."""
        tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        if cfg.model_type != {MMBERT: "modernbert", QWEN: "qwen3"}[model]:
            raise ValueError("Reader architecture mismatch")
        if model == QWEN:
            cfg.use_cache = False
        state = (
            None
            if checkpoint is None
            else torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=os.name != "nt")
        )
        bidir = False
        if state is not None:
            config = state["config"]
            bidir = bool(config.get("bidir", False))
            if bidir and model != QWEN:
                del state
                raise ValueError("Incompatible reader checkpoint")
            expected_cards = getattr(table, "card_format", "qcards")
            got_cards = "qcards-v21" if config.get("cards") == "qcards-v2.1" else config.get("cards")
            expected = {
                "model": model,
                "readout": "card" if (model == MMBERT or bidir) else "slots",
                "card_tokens": card_tokens,
            }
            if got_cards != expected_cards or any(config.get(k) != v for k, v in expected.items()):
                del state
                raise ValueError("Incompatible reader checkpoint")
        builder = Builder(model, tok, table, card_tokens=card_tokens, bidir=bidir)
        if state is None or "adapter" in state:
            encoder = AutoModel.from_pretrained(
                str(base),
                config=cfg,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
        else:
            encoder = AutoModel.from_config(cfg, attn_implementation="sdpa", dtype=torch.float32)
        reader = cls(encoder, cfg.hidden_size, builder.pad)
        reader.amp_dtype = torch.float16 if model == MMBERT else torch.bfloat16
        if bidir:
            reader.bidir = True
            for layer in reader.encoder.layers:
                layer.self_attn.is_causal = False
        if state is None:
            return reader, builder
        if "adapter" in state:
            config = state["config"]
            rank = config.get("adapter_rank")
            alpha = config.get("adapter_alpha")
            dropout = config.get("adapter_dropout")
            if (
                model != QWEN
                or config.get("adapter") != "lora"
                or type(rank) is not int
                or rank <= 0
                or type(alpha) not in (int, float)
                or alpha <= 0
                or type(dropout) not in (int, float)
                or not (0 <= dropout < 1)
            ):
                raise ValueError("Unexpected Qwen LoRA recipe")
            adapters.apply(reader, rank=rank, alpha=alpha, dropout=dropout)
            adapters.load_trainable(reader, state["adapter"])
            if merge:
                adapters.merge(reader)
        else:
            reader.load_state_dict(state["model"])
        return reader.eval(), builder

    @classmethod
    def load_shared(
        cls,
        base: Path,
        base_weights: Path,
        table: qcards.Table,
        checkpoints: Sequence[Path],
        device: str,
        *,
        fp16: bool = True,
        card_tokens: int = CARD_TOKENS,
    ) -> list[tuple[Reader, Builder]]:
        """Load one shared frozen Qwen base encoder and wrap distinct unmerged LoRA readers around it."""
        if not checkpoints:
            return []
        from .io import digest

        tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        if cfg.model_type != "qwen3":
            raise ValueError("Shared reader base requires Qwen3 architecture")
        cfg.use_cache = False
        base_cfg_sha = digest(base / "config.json")

        base_state = torch.load(base_weights, weights_only=True, map_location="cpu", mmap=os.name != "nt")
        if (
            not isinstance(base_state, dict)
            or base_state.keys() & {"config", "encoder"} != {"config", "encoder"}
            or not isinstance(base_state["config"], dict)
            or not isinstance(base_state["encoder"], dict)
        ):
            del base_state
            raise ValueError(f"Expected shared Qwen base checkpoint: {base_weights}")
        if base_state["config"].get("base_config_sha256") != base_cfg_sha:
            del base_state
            raise ValueError(f"Shared base configuration mismatch: {base_weights}")

        target_dtype = torch.float16 if fp16 else torch.float32
        with torch.device("meta"):
            base_encoder = AutoModel.from_config(cfg, attn_implementation="sdpa")
        base_encoder.load_state_dict(base_state["encoder"], strict=True, assign=True)
        del base_state
        # Re-materialize non-persistent rotary_emb buffers (inv_freq) off meta device cleanly
        base_encoder.rotary_emb = type(base_encoder.rotary_emb)(config=cfg, device=device)
        base_encoder = base_encoder.to(device=device, dtype=target_dtype).eval().requires_grad_(False)

        expected_cards = getattr(table, "card_format", "qcards")
        loaded: list[tuple[Reader, Builder]] = []
        for ckpt in checkpoints:
            state = torch.load(ckpt, weights_only=True, map_location="cpu", mmap=os.name != "nt")
            if not isinstance(state, dict) or "adapter" not in state or not isinstance(state.get("config"), dict):
                del state
                raise ValueError(f"Expected Qwen LoRA adapter checkpoint: {ckpt}")
            config = state["config"]
            bidir = bool(config.get("bidir", False))
            got_cards = "qcards-v21" if config.get("cards") == "qcards-v2.1" else config.get("cards")
            expected = {
                "model": QWEN,
                "readout": "card" if bidir else "slots",
                "card_tokens": card_tokens,
            }
            if got_cards != expected_cards or any(config.get(k) != v for k, v in expected.items()):
                del state
                raise ValueError(f"Incompatible shared Qwen adapter checkpoint: {ckpt}")
            if "base_config_sha256" in config and config["base_config_sha256"] != base_cfg_sha:
                del state
                raise ValueError(f"Adapter backbone configuration mismatch: {ckpt}")
            rank = config.get("adapter_rank")
            alpha = config.get("adapter_alpha")
            dropout = config.get("adapter_dropout")
            if (
                config.get("adapter") != "lora"
                or type(rank) is not int
                or rank <= 0
                or type(alpha) not in (int, float)
                or alpha <= 0
                or type(dropout) not in (int, float)
                or not (0 <= dropout < 1)
            ):
                del state
                raise ValueError(f"Unexpected Qwen LoRA recipe: {ckpt}")

            builder = Builder(QWEN, tok, table, card_tokens=card_tokens, bidir=bidir)
            with torch.device("meta"):
                shell = AutoModel.from_config(cfg, attn_implementation="sdpa")
            shell.embed_tokens = base_encoder.embed_tokens
            shell.rotary_emb = base_encoder.rotary_emb
            for s_layer, b_layer in zip(shell.layers, base_encoder.layers, strict=True):
                s_layer.input_layernorm = b_layer.input_layernorm
                s_layer.post_attention_layernorm = b_layer.post_attention_layernorm
                s_layer.self_attn.q_norm = b_layer.self_attn.q_norm
                s_layer.self_attn.k_norm = b_layer.self_attn.k_norm
                s_layer.self_attn.is_causal = not bidir
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(
                        s_layer.self_attn,
                        name,
                        adapters.LoRALinear(
                            getattr(b_layer.self_attn, name),
                            rank=rank,
                            alpha=alpha,
                            dropout=0.0,
                            allow_fp16=fp16,
                        ),
                    )
                for name in ("gate_proj", "up_proj", "down_proj"):
                    setattr(
                        s_layer.mlp,
                        name,
                        adapters.LoRALinear(
                            getattr(b_layer.mlp, name),
                            rank=rank,
                            alpha=alpha,
                            dropout=0.0,
                            allow_fp16=fp16,
                        ),
                    )
            shell.norm.weight = nn.Parameter(
                torch.empty_like(base_encoder.norm.weight, device=device, dtype=target_dtype), requires_grad=True
            )

            reader = cls(shell, cfg.hidden_size, builder.pad)
            reader.head.to(device=device, dtype=torch.float32)
            reader.amp_dtype = torch.bfloat16
            reader.bidir = bidir

            raw_adapter = state["adapter"]
            expected_trainable = adapters.trainable_state(reader)
            if expected_trainable.keys() != raw_adapter.keys() or not any(
                key.endswith(".lora_A") for key in expected_trainable
            ):
                del state
                raise ValueError(f"Adapter keys differ from shared reader: {ckpt}")
            cast_adapter: dict[str, Tensor] = {}
            for key, tensor in raw_adapter.items():
                if tensor.shape != expected_trainable[key].shape or tensor.dtype not in (torch.float32, torch.float16):
                    del state
                    raise ValueError(f"Incompatible shared adapter tensor {key}: {ckpt}")
                dst_dtype = torch.float32 if key.startswith("head.") else target_dtype
                cast_adapter[key] = tensor.to(device=device, dtype=dst_dtype)
            reader.load_state_dict(cast_adapter, strict=False)
            del state, cast_adapter

            for mod in reader.modules():
                if isinstance(mod, adapters.LoRALinear):
                    mod.fold_scale()
            # When only a single adapter is loaded (e.g. Balanced preset), merge it into
            # the base weights in-place so serving pays zero dynamic LoRA GEMM overhead.
            if len(checkpoints) == 1:
                with torch.no_grad():
                    for layer in reader.encoder.layers:
                        for parent, names in (
                            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
                        ):
                            for name in names:
                                mod = getattr(parent, name)
                                if isinstance(mod, adapters.LoRALinear):
                                    scale = 1.0 if mod._folded_scale else (mod.alpha / mod.rank)
                                    merged = (
                                        mod.base.weight.float() + scale * (mod.lora_B.float() @ mod.lora_A.float())
                                    ).to(mod.base.weight.dtype)
                                    mod.base.weight.copy_(merged)
                                    setattr(parent, name, mod.base)
            reader.requires_grad_(False).eval()
            if any(p.is_meta for p in reader.parameters()) or any(b.is_meta for b in reader.buffers()):
                raise RuntimeError(f"Uninitialized meta tensor in shared reader: {ckpt}")
            loaded.append((reader, builder))
        return loaded


class Scorer:
    """Batch a reader by padded token count and restore the original row order."""

    def __init__(
        self,
        reader: Reader,
        builder: Builder,
        device: str,
        *,
        fp16: bool = True,
        budget: int = 4096,
        size: int = 8,
    ) -> None:
        self.reader = reader.eval()
        if fp16:
            self.reader.encoder.half()
        self.reader.to(device)
        self.builder = builder
        self.budget, self.size = budget, size
        self._fixed_shapes = fp16 and self.reader.head.weight.is_cuda
        self._graphs: _EncoderGraphs | None = None
        # Fast mode (see _packed.enable): packed mmBERT/Qwen, or fused Qwen projections.
        self._packed: PackedReader | PackedQwen | None = None
        self._fused: FusedQwen | None = None

    def same_inputs(self, other: Scorer) -> bool:
        """True when ``other`` packs and uploads identical tensors, so one upload serves both."""
        return self is other or (
            self._fixed_shapes == other._fixed_shapes
            and (self.budget, self.size) == (other.budget, other.size)
            and self.reader.pad == other.reader.pad
            and self.reader.head.weight.device == other.reader.head.weight.device
            and (self._packed is None) == (other._packed is None)
            and self.builder.same_inputs(other.builder)
        )

    def _groups(self, inputs: Inputs) -> Iterator[tuple[list[ListInput], list[ListInput], int, int]]:
        """Yield real rows, padded rows, padded width and the number of real readouts."""
        if not self._fixed_shapes:
            for batch in batches(inputs, self.budget, self.size):
                yield batch, batch, (max(len(x.tokens) for x in batch) + 7) // 8 * 8, sum(len(x.ends) for x in batch)
            return
        # Serving and saved predictions must use the same shapes. Repeated rows
        # fill the GPU batch only; no extra readouts reach a decision or a loss.
        items = [inputs.pack(i) for i in range(len(inputs.rows))]
        shapes = ((len(x.tokens), len(x.ends)) for x in items)
        for group, height, width in fixed_batches(shapes, multiple=64, budget=self.budget, size=self.size):
            real = [items[i] for i in group]
            padded = real + [real[-1]] * (height - len(real))
            yield real, padded, width, len(real) * len(real[0].ends)

    @torch.inference_mode()
    def prepare(
        self, texts: Sequence[str], lists: Sequence[list[str]], cards: dict[tuple[str, str], str] | None = None
    ) -> Prepared:
        """Pack and upload one request. Readers with ``same_inputs`` can share the result."""
        inputs = Inputs(
            self.builder, [{"string": s, "candidates": c} for s, c in zip(texts, lists, strict=True)], cards
        )
        groups: list[tuple[list[ListInput], _Tensors | Batch, int]]
        if self._packed is not None:
            items = [inputs.pack(i) for i in range(len(inputs.rows))]
            groups = [(rows, batch, batch.count) for rows, batch in self._packed.batches(items)]
        else:
            groups = [
                (real, self.reader._tensors(padded, width), count)
                for real, padded, width, count in self._groups(inputs)
            ]
        return Prepared(len(texts), groups)

    @property
    def device(self) -> torch.device:
        return self.reader.head.weight.device

    def concurrent(self, others: Sequence[Scorer]) -> Concurrent | None:
        """Score one shared request with this reader and ``others`` on one CUDA stream each.

        Returns None unless every reader is a CUDA scorer that accepts the same prepared
        inputs on the same device. Callers then run the readers one after another.
        """
        readers = [self, *others]
        if (
            len(readers) < 2
            or self.device.type != "cuda"
            or any(not isinstance(r, Scorer) or r.device != self.device or not self.same_inputs(r) for r in others)
            or len({id(r) for r in readers}) != len(readers)
        ):
            return None
        return Concurrent(readers)

    @torch.inference_mode()
    def launch(self, prepared: Prepared) -> Launched:
        """Enqueue a prepared request on the current stream without waiting for the device."""
        # Avoid one GPU synchronization per score vector. Keep the original
        # sigmoid and head shapes, then transfer the entire request once.
        layout: list[tuple[int, int]] = []
        chunks = []
        for batch, tensors, count in prepared.groups:
            layout.extend((row.index, len(row.ends)) for row in batch)
            if isinstance(tensors, Batch):
                if self._packed is None:
                    raise RuntimeError("Packed inputs require a packed reader")
                logits = self._packed.run(tensors)
            else:
                logits = self.reader._run(tensors, self._graphs, self._fused)
            chunks.append(logits.sigmoid()[:count])
        return Launched(prepared.rows, layout, torch.cat(chunks) if chunks else None)

    @torch.inference_mode()
    def collect(self, launched: Launched) -> list[list[float]]:
        """Copy launched scores to the host in the original row order."""
        if launched.values is None:
            return []
        values = launched.values.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite reader score")
        result: list[list[float]] = [[] for _ in range(launched.rows)]
        at = 0
        for index, count in launched.layout:
            result[index] = values[at : at + count].tolist()
            at += count
        if at != len(values) or len(launched.layout) != launched.rows:
            raise RuntimeError("Reader returned misaligned scores")
        return result

    def run(self, prepared: Prepared) -> list[list[float]]:
        """Score a prepared request in the original row order."""
        return self.collect(self.launch(prepared))

    @torch.inference_mode()
    def score(
        self, texts: Sequence[str], lists: Sequence[list[str]], cards: dict[tuple[str, str], str] | None = None
    ) -> list[list[float]]:
        """Score only the supplied candidates. Never pass labels into prediction."""
        if self._packed is not None and len(texts) > OVERLAP_MIN:
            # Rows are scored independently, so the split changes no value.
            head = self.launch(self.prepare(texts[:OVERLAP_ROWS], lists[:OVERLAP_ROWS], cards))
            tail = self.launch(self.prepare(texts[OVERLAP_ROWS:], lists[OVERLAP_ROWS:], cards))
            return self.collect(head) + self.collect(tail)
        return self.run(self.prepare(texts, lists, cards))


@dataclass(frozen=True)
class _Tensors:
    tokens: Tensor
    attention: Tensor
    positions: Tensor
    padded: bool


@dataclass(frozen=True)
class Prepared:
    """One request packed into reader microbatches and uploaded to the reader device."""

    rows: int
    groups: list[tuple[list[ListInput], _Tensors | Batch, int]]


@dataclass(frozen=True)
class Launched:
    """Scores of one prepared request, enqueued on the device in microbatch order."""

    rows: int
    layout: list[tuple[int, int]]
    values: Tensor | None


class Concurrent:
    """Run readers that share one prepared request concurrently, one CUDA stream each.

    Each reader performs exactly the same kernels as a sequential call, so the scores
    are identical. Graph replays overlap only when the readers use different graph
    arenas, which ``serving.cuda_graphs`` assigns to every additional Qwen reader.
    """

    def __init__(self, readers: Sequence[Scorer]) -> None:
        self.readers = list(readers)
        self.device = self.readers[0].device
        self.streams = [torch.cuda.Stream(device=self.device) for _ in self.readers]

    @torch.inference_mode()
    def __call__(self, prepared: Prepared) -> list[list[list[float]]]:
        """Return one score list per reader, in reader order."""
        launched: list[Launched] = []
        with torch.cuda.device(self.device):
            main = torch.cuda.current_stream()
            started = []
            try:
                for reader, stream in zip(self.readers, self.streams, strict=True):
                    # The prepared tensors were uploaded on the calling stream.
                    stream.wait_stream(main)
                    started.append(stream)
                    with torch.cuda.stream(stream):
                        launched.append(reader.launch(prepared))
            finally:
                # Join every started stream, even after an error. Memory allocated on
                # the calling stream, including the prepared inputs, is then reused
                # only after both readers have finished with it.
                for stream in started:
                    main.wait_stream(stream)
            for item in launched:
                if item.values is not None:
                    item.values.record_stream(main)
        return [reader.collect(item) for reader, item in zip(self.readers, launched, strict=True)]
