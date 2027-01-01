"""Listwise mmBERT and Qwen3 scoring for the shared-base release."""

from __future__ import annotations

import math
import os
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from . import CARD_TOKENS, MAX_CANDIDATES, adapters, qcards
from ._batching import fixed_batches
from ._packed import Batch
from .io import Row, candidates, digest

if TYPE_CHECKING:
    from ._packed import PackedQwen, PackedReader

# Serialized checkpoint IDs, independent of the Qwen3-4B snapshot directory.
MMBERT = "base"
QWEN = "qwen3-1.7b"
BODY_CACHE = 65536
READER_QUERY_LIMIT = 2048
# Fast-mode mmBERT packs the first rows of a large request while the GPU scores them.
OVERLAP_ROWS, OVERLAP_MIN = 128, 160


@dataclass
class ListInput:
    """One packed list with readout positions."""

    index: int
    tokens: list[int]
    ends: list[int]


class Builder:
    """Pre-tokenize position markers and relationship tags once per reader."""

    def __init__(
        self,
        model: str,
        tokenizer: PreTrainedTokenizerBase,
        table: qcards.Table,
        *,
        bidir: bool = False,
    ) -> None:
        if model not in (MMBERT, QWEN):
            raise ValueError("Unknown reader")
        self.model = model
        self.table = table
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
        positions = range(1, MAX_CANDIDATES + 1)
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
            new = {t: array("i", seq[:CARD_TOKENS]) for t, seq in zip(missing, self.encode(missing), strict=True)}
            if len(new) <= BODY_CACHE:
                cache.update(new)
            found = [new[t] if got is None else got for t, got in zip(texts, found, strict=True)]
        return cast("list[array[int]]", found)


class Inputs:
    """Cache query-dependent bodies. List order and relationship tags remain dynamic."""

    def __init__(self, builder: Builder, rows: list[Row], cards: dict[tuple[str, str], str] | None = None) -> None:
        """Optionally share ``cards``, card body text keyed by (string, ROR ID), between readers."""
        self.builder = builder
        self.rows = rows
        # Keep the answer slots and complete candidate layout even for long queries.
        self.prefixes = [
            [builder.cls, *s[:READER_QUERY_LIMIT], builder.sep] for s in builder.encode([r["string"] for r in rows])
        ]
        if cards is None:
            cards = {}
        index: dict[str, int] = {}
        self.bodies: list[dict[str, int]] = []
        for r in rows:
            ids = candidates(r)
            if len(ids) > MAX_CANDIDATES:
                raise ValueError("Reader capacity exceeded")
            text = r["string"]
            q = None
            positions = {}
            for rid in ids:
                body = cards.get((text, rid))
                if body is None:
                    if q is None:
                        q = qcards.Query(text)
                    body = cards[text, rid] = builder.table.body(rid, q)
                positions[rid] = index.setdefault(body, len(index))
            self.bodies.append(positions)
        self.body_tokens: Sequence[Sequence[int]] = builder.bodies(list(index))

    def pack(self, i: int) -> ListInput:
        """Truncate only the card body, preserving all tags and trailing answer slots."""
        r = self.rows[i]
        ids = r["candidates"]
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
        return ListInput(i, tokens, ends)


def batches(inputs: Inputs, budget: int, size: int) -> list[list[ListInput]]:
    """Bucket by actual token length within the padded token budget."""
    items = [inputs.pack(i) for i in range(len(inputs.rows))]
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
    return result


def load_checkpoint(path: Path, key: str) -> Row:
    """Validate the envelope before interpreting reader weights."""
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=os.name != "nt")
    if (
        not isinstance(state, dict)
        or state.keys() & {"model", "encoder", "adapter"} != {key}
        or not isinstance(state.get("config"), dict)
        or not isinstance(state[key], dict)
    ):
        raise ValueError(f"Expected {key} checkpoint: {path}")
    return state


def _validate_reader(config: Row, model: str) -> None:
    bidir = config.get("bidir", False)
    expected = {
        "model": model,
        "readout": "card" if model == MMBERT or bidir else "slots",
        "card_tokens": CARD_TOKENS,
        "cards": qcards.Table.card_format,
    }
    if type(bidir) is not bool or (bidir and model != QWEN) or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible reader checkpoint")


def load_adapter(path: Path, base: Path) -> tuple[Row, Row]:
    """Check the LoRA recipe and backbone identity for export and serving."""
    state = load_checkpoint(path, "adapter")
    config = state["config"]
    _validate_reader(config, QWEN)
    if "base_config_sha256" in config and config["base_config_sha256"] != digest(base / "config.json"):
        raise ValueError(f"Adapter backbone configuration mismatch: {path}")
    rank, alpha, dropout = (config.get(f"adapter_{k}") for k in ("rank", "alpha", "dropout"))
    if (
        config.get("adapter") != "lora"
        or type(rank) is not int
        or rank <= 0
        or type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or alpha <= 0
        or type(dropout) not in (int, float)
        or not 0 <= dropout < 1
    ):
        raise ValueError(f"Unexpected Qwen LoRA recipe: {path}")
    return config, state["adapter"]


class Reader(nn.Module):
    """A single fp32 binary head over the selected token states of one backbone."""

    def __init__(self, encoder: nn.Module, hidden_size: int, pad: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, 1, dtype=torch.float32)
        self.pad = pad
        self.bidir = False

    def forward(self, batch: list[ListInput]) -> Tensor:
        """Return a flat vector of logits in row order then candidate order."""
        width = (max(len(x.tokens) for x in batch) + 7) // 8 * 8
        return self._run(self._tensors(batch, width))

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
        return _Tensors(tokens, attention, positions)

    def _run(self, inputs: _Tensors) -> Tensor:
        """Use the Transformers encoder with the reader's trained attention direction."""
        tokens, attention, positions = inputs.tokens, inputs.attention, inputs.positions
        if self.bidir:
            batch, length = attention.shape
            mask = attention[:, None, None, :].expand(batch, 1, length, length)
            hidden = self.encoder(input_ids=tokens, attention_mask={"full_attention": mask}).last_hidden_state
        else:
            hidden = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        return self.head(hidden.flatten(0, 1).index_select(0, positions).float()).flatten()

    @classmethod
    def load(cls, base: Path, table: qcards.Table, checkpoint: Path) -> tuple[Reader, Builder]:
        """Load the full mmBERT checkpoint with its local configuration and tokenizer."""
        cfg = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        if cfg.model_type != "modernbert":
            raise ValueError("Reader architecture mismatch")
        # The fallback must work even if Triton is installed but compilation failed.
        cfg.reference_compile = False
        state = load_checkpoint(checkpoint, "model")
        _validate_reader(state["config"], MMBERT)
        tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        builder = Builder(MMBERT, tokenizer, table)
        encoder = AutoModel.from_config(cfg, attn_implementation="sdpa", dtype=torch.float32)
        reader = cls(encoder, cfg.hidden_size, builder.pad)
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
    ) -> list[tuple[Reader, Builder]]:
        """Share one frozen Qwen encoder across the pair or merge the single Balanced adapter."""
        if len(checkpoints) not in (1, 2):
            raise ValueError("Expected one or two Qwen adapters")

        tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        if cfg.model_type != "qwen3":
            raise ValueError("Shared reader base requires Qwen3 architecture")
        cfg.use_cache = False
        base_cfg_sha = digest(base / "config.json")

        base_state = load_checkpoint(base_weights, "encoder")
        if base_state["config"].get("model") != QWEN or base_state["config"].get("base_config_sha256") != base_cfg_sha:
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

        loaded: list[tuple[Reader, Builder]] = []
        for i, ckpt in enumerate(checkpoints):
            config, raw_adapter = load_adapter(ckpt, base)
            rank, alpha = config["adapter_rank"], config["adapter_alpha"]
            bidir = config.get("bidir", False)
            if bidir != (i == 0) or config.get("base_config_sha256") != base_cfg_sha:
                raise ValueError(f"Unexpected shared adapter order or backbone: {ckpt}")
            builder = Builder(QWEN, tok, table, bidir=bidir)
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
                for target, source, names in (
                    (s_layer.self_attn, b_layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                    (s_layer.mlp, b_layer.mlp, ("gate_proj", "up_proj", "down_proj")),
                ):
                    for name in names:
                        projection = adapters.LoRALinear(
                            getattr(source, name), rank=rank, alpha=alpha, dropout=0.0, allow_fp16=fp16
                        )
                        setattr(target, name, projection)
            shell.norm.weight = nn.Parameter(
                torch.empty_like(base_encoder.norm.weight, device=device, dtype=target_dtype), requires_grad=True
            )

            reader = cls(shell, cfg.hidden_size, builder.pad)
            reader.head.to(device=device, dtype=torch.float32)
            reader.bidir = bidir

            expected_trainable = adapters.trainable_state(reader)
            if expected_trainable.keys() != raw_adapter.keys() or not any(
                key.endswith(".lora_A") for key in expected_trainable
            ):
                raise ValueError(f"Adapter keys differ from shared reader: {ckpt}")
            cast_adapter: dict[str, Tensor] = {}
            for key, tensor in raw_adapter.items():
                if tensor.shape != expected_trainable[key].shape or tensor.dtype not in (torch.float32, torch.float16):
                    raise ValueError(f"Incompatible shared adapter tensor {key}: {ckpt}")
                dst_dtype = torch.float32 if key.startswith("head.") else target_dtype
                cast_adapter[key] = tensor.to(device=device, dtype=dst_dtype)
            reader.load_state_dict(cast_adapter, strict=False)
            del raw_adapter, cast_adapter

            for mod in reader.modules():
                if isinstance(mod, adapters.LoRALinear):
                    mod.fold_scale()
            # Balanced owns the base, so its one update can be merged in place.
            if len(checkpoints) == 1:
                with torch.no_grad():
                    for path, mod in list(reader.named_modules()):
                        if isinstance(mod, adapters.LoRALinear):
                            parent, _, name = path.rpartition(".")
                            merged = mod.base.weight.float() + mod.lora_B.float() @ mod.lora_A.float()
                            mod.base.weight.copy_(merged)
                            setattr(reader.get_submodule(parent), name, mod.base)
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
        self._packed: PackedReader | PackedQwen | None = None

    def _groups(self, inputs: Inputs) -> Iterator[tuple[list[ListInput], list[ListInput], int, int]]:
        """Yield real rows, padded rows, padded width and the number of real readouts."""
        if not self._fixed_shapes:
            for batch in batches(inputs, self.budget, self.size):
                yield batch, batch, (max(len(x.tokens) for x in batch) + 7) // 8 * 8, sum(len(x.ends) for x in batch)
            return
        # Serving and saved predictions must use the same shapes. Repeated rows
        # fill the GPU batch only; no extra readouts reach a decision.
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
        """Pack and upload one request."""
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
                logits = self.reader._run(tensors)
            # Sigmoid maps infinities to plausible scores. Carry a failure sentinel
            # through the existing single host transfer and ignore padding readouts.
            chunks.append(torch.where(torch.isfinite(logits), logits.sigmoid(), torch.nan)[:count])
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


def load_scorer(base: Path, table: qcards.Table, checkpoint: Path, device: str) -> Scorer:
    """Load the mmBERT scorer with fixed CUDA buckets or dynamic CPU padding."""
    reader, builder = Reader.load(base, table, checkpoint)
    cuda = torch.device(device).type == "cuda"
    budget, size = (4096, 16) if cuda else (16384, 64)
    return Scorer(reader, builder, device, fp16=cuda, budget=budget, size=size)
