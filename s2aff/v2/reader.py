"""Listwise mmBERT and Qwen3 scoring with the same packing path in training and serving."""

from __future__ import annotations

import os
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from . import CARD_TOKENS, LIST_SIZES, adapters, qcards
from ._batching import fixed_batches
from .io import Row, candidates
from .serving import _EncoderGraphs

MMBERT = "base"
QWEN = "qwen3-1.7b"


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

    def __init__(self, model: str, tokenizer: PreTrainedTokenizerBase, table: qcards.Table) -> None:
        if model not in (MMBERT, QWEN):
            raise ValueError("Unknown reader")
        self.model = model
        self.table = table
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

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Encode without adding implicit special tokens."""
        return [
            item.ids
            for i in range(0, len(texts), 2048)
            for item in self.tok.encode_batch_fast(texts[i : i + 2048], add_special_tokens=False)
        ]


class Inputs:
    """Cache query-dependent bodies. List order and relationship tags remain dynamic."""

    def __init__(self, builder: Builder, rows: list[Row]) -> None:
        self.builder = builder
        self.rows = rows
        self.prefixes = [[builder.cls, *s, builder.sep] for s in builder.encode([r["string"] for r in rows])]
        index: dict[str, int] = {}
        self.bodies: list[dict[str, int]] = []
        for r in rows:
            ids = candidates(r)
            if max(len(ids), len(r.get("required", []))) > max(LIST_SIZES):
                raise ValueError("Reader capacity exceeded")
            q = qcards.Query(r["string"])
            self.bodies.append(
                {
                    rid: index.setdefault(builder.table.body(rid, q), len(index))
                    for rid in dict.fromkeys(ids + r.get("required", []))
                }
            )
        self.body_tokens = [seq[:CARD_TOKENS] for seq in builder.encode(list(index))]

    def pack(self, i: int, rng: random.Random | None = None) -> ListInput:
        """Truncate only the card body, preserving all tags and trailing answer slots."""
        r = self.rows[i]
        ids = r["candidates"] if rng is None else sample_ids(r, rng)
        b = self.builder
        tokens = self.prefixes[i].copy()
        ends = []
        for j, (rid, tags) in enumerate(zip(ids, b.table.tags(ids), strict=True)):
            tokens.extend(b.marks[j])
            tokens.extend(self.body_tokens[self.bodies[i][rid]])
            for tag in tags:
                tokens.extend(b.tags[tag])
            tokens.append(b.sep)
            if b.model == MMBERT:
                ends.append(len(tokens) - 1)
        if b.model == QWEN:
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

    def forward(self, batch: list[ListInput]) -> Tensor:
        """Return a flat vector of logits in row order then candidate order."""
        width = (max(len(x.tokens) for x in batch) + 7) // 8 * 8
        return self._logits(batch, width)

    def _logits(self, batch: list[ListInput], width: int, graphs: _EncoderGraphs | None = None) -> Tensor:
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
        hidden = None
        if graphs is not None and not self.training and lengths[0] < width:
            hidden = graphs.replay(self.encoder, tokens, attention)
        if hidden is None:
            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.training and device.type == "cuda"):
                hidden = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        return self.head(hidden.flatten(0, 1).index_select(0, positions).float()).flatten()

    @classmethod
    def load(
        cls, model: str, base: Path, table: qcards.Table, checkpoint: Path | None = None, *, merge: bool = True
    ) -> tuple[Reader, Builder]:
        """Load a local base for training, a plain checkpoint or a verified Qwen adapter."""
        tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        builder = Builder(model, tok, table)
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
        if state is not None:
            config = state["config"]
            expected = {
                "model": model,
                "readout": "slots" if model == QWEN else "card",
                "cards": "qcards",
                "card_tokens": CARD_TOKENS,
            }
            if any(config.get(k) != v for k, v in expected.items()):
                del state
                raise ValueError("Incompatible reader checkpoint")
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
        if state is None:
            return reader, builder
        if "adapter" in state:
            config = state["config"]
            if model != QWEN or (
                config["adapter"],
                config["adapter_rank"],
                config["adapter_alpha"],
                config["adapter_dropout"],
            ) != ("lora", adapters.RANK, adapters.ALPHA, adapters.DROPOUT):
                raise ValueError("Unexpected Qwen LoRA recipe")
            adapters.apply(reader)
            adapters.load_trainable(reader, state["adapter"])
            if merge:
                adapters.merge(reader)
        else:
            reader.load_state_dict(state["model"])
        return reader.eval(), builder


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

    def _scores(self, inputs: Inputs) -> Iterator[tuple[list[ListInput], Tensor]]:
        if not self._fixed_shapes:
            for batch in batches(inputs, self.budget, self.size):
                yield batch, self.reader(batch).sigmoid()
            return
        # Serving and saved predictions must use the same shapes. Repeated rows
        # fill the GPU batch only; no extra readouts reach a decision or a loss.
        items = [inputs.pack(i) for i in range(len(inputs.rows))]
        shapes = ((len(x.tokens), len(x.ends)) for x in items)
        for group, height, width in fixed_batches(shapes, multiple=64, budget=self.budget, size=self.size):
            real = [items[i] for i in group]
            padded = real + [real[-1]] * (height - len(real))
            values = self.reader._logits(padded, width, self._graphs).sigmoid()
            yield real, values[: len(real) * len(real[0].ends)]

    @torch.inference_mode()
    def score(self, texts: Sequence[str], lists: Sequence[list[str]]) -> list[list[float]]:
        """Score only the supplied candidates. Never pass labels into prediction."""
        inputs = Inputs(self.builder, [{"string": s, "candidates": c} for s, c in zip(texts, lists, strict=True)])
        # Avoid one GPU synchronization per score vector. Keep the original
        # sigmoid and head shapes, then transfer the entire request once.
        layout: list[tuple[int, int]] = []
        chunks = []
        for batch, scores in self._scores(inputs):
            layout.extend((row.index, len(row.ends)) for row in batch)
            chunks.append(scores)
        if not chunks:
            return []
        values = torch.cat(chunks).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite reader score")
        result: list[list[float]] = [[] for _ in texts]
        at = 0
        for index, count in layout:
            result[index] = values[at : at + count].tolist()
            at += count
        if at != len(values) or len(layout) != len(texts):
            raise RuntimeError("Reader returned misaligned scores")
        return result
