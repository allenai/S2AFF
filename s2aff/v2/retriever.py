"""SPECTER3-base retrieval, exact vector search and round-robin segment search."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from . import _bundle
from ._batching import fixed_batches
from .io import Row, digest, rows, unique
from .serving import _supports_bf16

if TYPE_CHECKING:
    from ._packed import PackedIndex

QUERY_LIMIT = 512
CARD_LIMIT = 256
REVISION = "4aee61ee243aa30347927735812b2748cd159b2d"
INSTRUCT = "Instruct: Given an affiliation string, retrieve the research organizations it names\nQuery: "
Tokens = list[int]

MARKER = re.compile(r"(?:^|(?<=\s))\(?\d{1,2}[.)](?=\s)")
SEPARATORS = re.compile(r"[;；|\n\r]+")
LEAD = re.compile(r"^\(?\d{1,2}[.)]\s*")
MIN_CHARS, MAX_SEGMENTS = 15, 12
RR_FULL, RR_ROUNDS = 4, 2
WRITTEN = re.compile(r"ror\.org/(0[a-z0-9]{6}\d{2})|grid\.\d{4,6}\.[0-9a-f]{1,2}", re.IGNORECASE)
_STANDALONE = re.compile(
    r"(?:(?:https?://)?ror\.org/)?(0[a-z0-9]{6}[0-9]{2})/?|(?:grid:\s*)?(grid\.[0-9]{4,6}\.[0-9a-f]{1,2})",
    re.IGNORECASE | re.ASCII,
)


def segments(text: str) -> list[str]:
    """Return the segments of a multi-org string, or an empty list when it should not be split."""
    numbered = len(MARKER.findall(text)) >= 2
    if not numbered and not SEPARATORS.search(text):
        return []
    parts: list[str] = []
    for chunk in SEPARATORS.split(text):
        if numbered:
            cuts = [m.start() for m in MARKER.finditer(chunk)]
            bounds = [0, *[c for c in cuts if c > 0], len(chunk)]
            parts.extend(chunk[a:b] for a, b in pairwise(bounds))
        else:
            parts.append(chunk)
    kept: list[str] = []
    for part in parts:
        part = LEAD.sub("", part.strip()).strip(" \t,.;:-")
        if len(part) >= MIN_CHARS and part not in kept and part != text.strip():
            kept.append(part)
    return kept[:MAX_SEGMENTS] if len(kept) >= 2 else []


def merge_rr(full: Tensor, segs: Tensor, depth: int) -> tuple[list[float], list[int]]:
    """First RR_FULL of the full list, then RR_ROUNDS rounds of each segment's next new card by score, then fill."""
    fv, fh = full.topk(depth)
    sv, sh = segs.topk(depth, dim=1)
    return merge_ranked((fv.tolist(), fh.tolist()), list(zip(sv.tolist(), sh.tolist(), strict=True)), depth)


def merge_ranked(
    full: tuple[list[float], list[int]], parts: list[tuple[list[float], list[int]]], depth: int
) -> tuple[list[float], list[int]]:
    """``merge_rr`` on already ranked (values, indices) lists of at least ``depth`` entries."""
    fv, fh = full
    out: dict[int, float] = dict(zip(fh[:RR_FULL], fv[:RR_FULL], strict=True))
    pointer = [0] * len(parts)
    for _ in range(RR_ROUNDS):
        picks: list[tuple[float, int]] = []
        for j, (vals, hits) in enumerate(parts):
            while pointer[j] < depth and hits[pointer[j]] in out:
                pointer[j] += 1
            if pointer[j] < depth:
                picks.append((vals[pointer[j]], hits[pointer[j]]))
                pointer[j] += 1
        # Two segments may share their next card: keep the first (higher score) only.
        for value, hit in sorted(picks, key=lambda p: -p[0]):
            out.setdefault(hit, value)
    for value, hit in zip(fv[:depth], fh[:depth], strict=True):
        out.setdefault(hit, value)
    items = list(out.items())[:depth]
    return [v for _, v in items], [h for h, _ in items]


# For two unit vectors, a 1024-term fp32 dot product has absolute error bounded by
# gamma_1024 (~6.11e-5). Comparing two different reductions of two scores needs
# four such bounds. Use the original reductions for any closer decision.
_RR_GAP = 0.00025
_Hits = tuple[list[float], list[int]]


def _stable_rr(full: _Hits, parts: list[_Hits], k: int) -> list[int] | None:
    """Use batched scores only when every choice in the requested prefix is separated."""
    values, hits = full
    if any(values[i] - values[i + 1] <= _RR_GAP for i in range(RR_FULL)):
        return None
    out = dict.fromkeys(hits[:RR_FULL])
    for _ in range(RR_ROUNDS):
        picks: dict[int, float] = {}
        for scores, ids in parts:
            available = (j for j, hit in enumerate(ids) if hit not in out)
            first, second = next(available, None), next(available, None)
            if first is None or second is None or scores[first] - scores[second] <= _RR_GAP:
                return None
            hit = ids[first]
            picks[hit] = max(scores[first], picks.get(hit, -float("inf")))
        ranked = sorted(picks, key=picks.__getitem__, reverse=True)
        for i, hit in enumerate(ranked):
            if i + 1 < len(ranked) and picks[hit] - picks[ranked[i + 1]] <= _RR_GAP:
                return None
            out[hit] = None
            if len(out) == k:
                return list(out)
    for i, j in pairwise(i for i, hit in enumerate(hits) if hit not in out):
        if values[i] - values[j] <= _RR_GAP:
            return None
        out[hits[i]] = None
        if len(out) == k:
            return list(out)
    return None


def tokenize(tok: PreTrainedTokenizerBase, texts: Sequence[str], prefix: str, limit: int) -> list[Tokens]:
    """Use each checkpoint's own special tokens and truncate including the prompt."""
    result: list[Tokens] = []
    for i in range(0, len(texts), 2048):
        batch = tok(
            [prefix + s for s in texts[i : i + 2048]],
            truncation=True,
            max_length=limit,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        result.extend(batch["input_ids"])
    if any(not x for x in result):
        raise ValueError("Tokenizer produced an empty sequence")
    return result


def batches(seqs: Sequence[Tokens], budget: int) -> Iterator[list[int]]:
    """Bucket by length under a padded token budget, allowing singleton overflow."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    i = 0
    while i < len(order):
        size = max(1, budget // len(seqs[order[i]]))
        yield order[i : i + size]
        i += size


class Retriever(nn.Module):
    """Share one fp32 encoder across queries and registry passages."""

    def __init__(self, encoder: nn.Module, pad: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.pad = pad
        self.check_precision()

    def check_precision(self) -> None:
        """Reject reduced-precision masters even if a caller converted an enclosing model."""
        if any(p.dtype != torch.float32 for p in self.encoder.parameters()):
            raise ValueError("SPECTER3 requires fp32 weights with bf16 autocast")

    @classmethod
    def load(cls, base: Path, weights: Path | None = None) -> tuple[Retriever, PreTrainedTokenizerBase]:
        """Read only local files. A weights-only checkpoint needs just the base config and tokenizer."""
        api = {"local_files_only": True, "trust_remote_code": False}
        tok = AutoTokenizer.from_pretrained(str(base), **api)
        cfg = AutoConfig.from_pretrained(str(base), **api)
        if cfg.model_type != "qwen3" or tok.pad_token_id is None:
            raise ValueError("Expected a local SPECTER3-base snapshot and tokenizer")
        cfg.use_cache = False
        # SPECTER3 stores theta in the Transformers 5 nested config. Legacy
        # Transformers 4 expects a flat value, whose default would be 10,000.
        if hasattr(cfg, "rope_theta") and getattr(cfg, "rope_parameters", None):
            cfg.rope_theta = cfg.rope_parameters["rope_theta"]
        if weights is None:
            encoder = AutoModel.from_pretrained(
                str(base), config=cfg, dtype=torch.float32, attn_implementation="sdpa", **api
            )
            return cls(encoder, tok.pad_token_id), tok
        state = torch.load(weights, map_location="cpu", mmap=os.name != "nt", weights_only=True)
        config = state["config"]
        expected = {
            "base": "specter3-base",
            "query_limit": QUERY_LIMIT,
            "card_limit": CARD_LIMIT,
            "amp": "bf16",
            "fold_key": "v2",
            "withdrawn": "drop",
        }
        if any(config.get(name) != value for name, value in expected.items()):
            del state
            raise ValueError("Incompatible SPECTER3 checkpoint configuration")
        if config.get("spec", {}).get("revision", REVISION) != REVISION:
            del state
            raise ValueError("SPECTER3 revision mismatch")
        if any(t.is_floating_point() and t.dtype != torch.float32 for t in state["model"].values()):
            del state
            raise ValueError("Retriever checkpoint must contain fp32 weights")
        model = cls(AutoModel.from_config(cfg, attn_implementation="sdpa", dtype=torch.float32), tok.pad_token_id)
        model.load_state_dict(state["model"])
        return model.eval(), tok

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Last non-padding token, normalized in fp32 outside mixed precision."""
        return self._vectors(ids, mask)

    def _vectors(self, ids: Tensor, mask: Tensor, *, checked: bool = False) -> Tensor:
        if not checked:
            self.check_precision()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=_supports_bf16(ids.device)):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        last = mask.shape[1] - 1 - mask.flip(1).long().argmax(1)
        vectors = hidden[torch.arange(len(ids), device=ids.device), last].float()
        return F.normalize(vectors, dim=-1)

    def encode(self, seqs: Sequence[Tokens], budget: int) -> Tensor:
        """Encode length-bucketed sequences and restore input order."""
        device = next(self.parameters()).device
        order: list[int] = []
        vectors: list[Tensor] = []
        for group in batches(seqs, budget):
            width = len(seqs[group[0]])
            # Right padding keeps real tokens at identical positions in every batch.
            ids = torch.tensor([seqs[i] + [self.pad] * (width - len(seqs[i])) for i in group], device=device)
            lengths = torch.tensor([len(seqs[i]) for i in group], device=device)
            mask = torch.arange(width, device=device) < lengths[:, None]
            vectors.append(self(ids, mask))
            order.extend(group)
        inverse = torch.tensor(order, device=device).argsort()
        return torch.cat(vectors).index_select(0, inverse)


def registry_passages(path: Path) -> dict[str, Row]:
    """Join dense text to ROR status before building the index or sampling negatives."""
    meta = unique(rows(path.parent / "ror_meta.jsonl"))
    if any(r["status"] not in ("active", "inactive", "withdrawn") for r in meta.values()):
        raise ValueError("Unknown ROR status")
    active = {rid for rid, r in meta.items() if r["status"] != "withdrawn"}
    cards = unique(rows(path))
    if not active or not active <= cards.keys() <= meta.keys():
        raise ValueError("Passage and ROR metadata coverage differ")
    if any(r.get("status", meta[rid]["status"]) != meta[rid]["status"] or not r["text"] for rid, r in cards.items()):
        raise ValueError("Invalid ROR passage or inconsistent status")
    return {rid: r for rid, r in cards.items() if rid in active}


def _checked_queries(vectors: Tensor) -> Tensor:
    """Reject a failed encoder batch before top-k can turn NaNs into plausible hits."""
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite retrieval query vectors")
    return vectors


class Index:
    """Exact search over an ordered registry, with optional query segmentation."""

    def __init__(
        self,
        model: Retriever,
        tokenizer: PreTrainedTokenizerBase,
        ids: list[str],
        matrix: Tensor,
        *,
        successors: dict[str, str] | None = None,
        grid: dict[str, str] | None = None,
    ) -> None:
        if not ids or len(ids) != len(set(ids)) or matrix.ndim != 2 or len(matrix) != len(ids):
            raise ValueError("Invalid registry coverage or embedding shape")
        if matrix.dtype != torch.float32 or not torch.allclose(
            matrix.norm(dim=1), matrix.new_ones(len(ids)), atol=1e-4
        ):
            raise ValueError("Expected finite normalized fp32 card vectors")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.ids = ids
        self.known = set(ids)
        self.successors = successors or {}
        self.grid = grid or {}
        self.matrix = matrix.to(next(model.parameters()).device)
        self._fixed_shapes = self.matrix.is_cuda
        # Fast mode (see _packed.enable): prefix-cached queries and a bf16 scan.
        self._packed: PackedIndex | None = None

    def standalone(self, text: str) -> list[str] | None:
        """Resolve a whole identifier, abstain on unknown IDs, or defer ordinary text to scoring."""
        match = _STANDALONE.fullmatch(text.strip())
        if match is None:
            return None
        rid = "https://ror.org/" + match[1].lower() if match[1] else self.grid.get(match[2].lower())
        if not rid:
            return []
        rid = self.successors.get(rid, rid)
        return [rid] if rid in self.known else []

    def written(self, text: str) -> Iterator[str]:
        """Prioritize explicit identifiers in text order, resolving withdrawn successors."""
        for match in WRITTEN.finditer(text.lower()):
            code = match[0]
            rid = "https://ror.org/" + match[1] if match[1] else self.grid.get(code) or self.grid.get(code[:-1])
            if rid:
                rid = self.successors.get(rid, rid)
                if rid in self.known:
                    yield rid

    @classmethod
    @torch.inference_mode()
    def build(cls, model: Retriever, tokenizer: PreTrainedTokenizerBase, passages: Path) -> Index:
        """Encode in bounded chunks, preserving ROR dump order."""
        cards = registry_passages(passages)
        model.eval()
        texts = [r["text"] for r in cards.values()]
        matrix = model.encode(tokenize(tokenizer, texts, "", CARD_LIMIT), 4096)
        return cls(
            model,
            tokenizer,
            list(cards),
            matrix,
            successors=json.loads((passages.parent / "successors.json").read_bytes()),
            grid=json.loads((passages.parent / "grid.json").read_bytes()),
        )

    def save(self, path: Path, checkpoint: Path, rich: Path) -> None:
        """Bind the matrix to its exact retriever and matching reader table."""
        torch.save(
            {
                "ids": self.ids,
                "matrix": self.matrix.cpu(),
                "checkpoint": digest(checkpoint),
                "rich": digest(rich),
                "grid": self.grid,
                "successors": self.successors,
            },
            path,
        )

    @classmethod
    def load(cls, base: Path, checkpoint: Path, directory: Path, device: str) -> Index:
        """Reject mismatched releases or checkpoint changes before searching."""
        manifest = _bundle.read_json(directory / "manifest.json")
        files = manifest["files"]
        _bundle.check_snapshot(
            files, {name: digest(base / name) for name in _bundle.SNAPSHOT_FILES if (base / name).is_file()}
        )
        if manifest["checkpoint_sha256"] != digest(checkpoint) or any(
            files[name] != digest(directory / name) for name in ("index.pt", "ror_rich.jsonl")
        ):
            raise ValueError("Index checksum mismatch")
        return cls._load(base, checkpoint, directory, device, manifest["checkpoint_sha256"], files)

    @classmethod
    def from_bundle(cls, bundle: _bundle.Bundle, device: str) -> Index:
        """Reuse the file digests checked by the enclosing immutable bundle loader."""
        root = bundle.root
        files = {k.removeprefix("registry/"): v for k, v in bundle.files.items() if k.startswith("registry/")}
        return cls._load(
            root / _bundle.RETRIEVER_BASE,
            root / "retriever.pt",
            root / "registry",
            device,
            bundle.files["retriever.pt"],
            files,
        )

    @classmethod
    def _load(
        cls, base: Path, checkpoint: Path, directory: Path, device: str, checkpoint_sha: str, files: Row
    ) -> Index:
        state = torch.load(directory / "index.pt", weights_only=True, mmap=os.name != "nt", map_location="cpu")
        if state["checkpoint"] != checkpoint_sha or state["rich"] != files["ror_rich.jsonl"]:
            del state
            raise ValueError("Index checksum mismatch")
        # The published 2.17 index retained just the last of two active records
        # (TU Darmstadt and its library). Rebuilt indexes filter collisions at source.
        if files["index.pt"] == "830ae18d3ada2e545cfd0f7df74f888dbc5010d58155413ed87c4ad9f6f5c192":
            state["grid"].pop("grid.6546.1", None)
        model, tok = Retriever.load(base, checkpoint)
        return cls(
            model.to(device),
            tok,
            state["ids"],
            state["matrix"],
            grid=state["grid"],
            successors=state["successors"],
        )

    def _queries(self, texts: Sequence[str]) -> Tensor:
        """Keep query shapes independent of neighboring requests, including the final short batch."""
        seqs = tokenize(self.tokenizer, texts, INSTRUCT, QUERY_LIMIT)
        if not self._fixed_shapes:
            return self.model.encode(seqs, 4096)
        device = self.matrix.device
        # Weights stay fixed during one request. Check them once, not per microbatch.
        self.model.check_precision()
        vectors = self.matrix.new_empty(len(seqs), self.matrix.shape[1])
        shapes = ((len(s), 1) for s in seqs)
        for group, height, width in fixed_batches(shapes, multiple=32, budget=2048, size=64, limit=QUERY_LIMIT):
            padded = group + [group[-1]] * (height - len(group))
            # Upload tokens, lengths and inverse permutation together without a host barrier.
            data = np.full((height, width + 2), self.model.pad, dtype=np.int64)
            for j, i in enumerate(padded):
                data[j, : len(seqs[i])] = seqs[i]
                data[j, width:] = len(seqs[i]), i
            payload = torch.from_numpy(data).to(device, non_blocking=True)
            ids = payload[:, :width].contiguous()
            mask = torch.arange(width, device=device) < payload[:, width : width + 1]
            # All-valid rows can select a different causal SDPA kernel. fixed_batches isolates them.
            encoded = self.model._vectors(ids, mask, checked=True)
            vectors[payload[: len(group), -1]] = encoded[: len(group)]
        return vectors

    def _blocks(self, queries: Tensor, depth: int) -> Iterator[tuple[Tensor, Tensor]]:
        """Use the same dot-product reduction for single requests and full GPU batches."""
        block = self._block(queries)
        for part in queries.split(block):
            values, ids = self._scores(part, block).topk(depth, dim=1)
            yield values[: len(part)], ids[: len(part)]

    def _block(self, queries: Tensor) -> int:
        return 32 if self._fixed_shapes else len(queries)

    def _scores(self, part: Tensor, block: int) -> Tensor:
        padded = F.pad(part, (0, 0, 0, block - len(part))) if len(part) < block else part
        return padded @ self.matrix.T

    def _ranked(
        self, queries: Tensor, depth: int, head: int | None = None
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Return the first ``head`` entries of each row's ``topk(depth)``, values and indices.

        When ``head < depth``, rank only ``head`` entries. Strictly decreasing values fix
        that prefix. Any equal or NaN value replays the whole block at the original depth,
        so tie order always comes from the reference ``topk(depth)`` call.
        """
        if head is None or head >= depth:
            values, ids = zip(*self._blocks(queries, depth), strict=True)
            return torch.cat(values).tolist(), torch.cat(ids).tolist()
        values, ids = zip(*self._blocks(queries, head), strict=True)
        scores, hits = torch.cat(values).tolist(), torch.cat(ids).tolist()
        block = self._block(queries)
        for b in sorted({i // block for i, row in enumerate(scores) if not all(map(float.__gt__, row, row[1:]))}):
            part = queries[b * block : (b + 1) * block]
            exact, order = self._scores(part, block).topk(depth, dim=1)
            at = b * block
            scores[at : at + len(part)] = exact[: len(part), :head].tolist()
            hits[at : at + len(part)] = order[: len(part), :head].tolist()
        return scores, hits

    def _top(self, queries: Tensor, depth: int, head: int | None = None) -> list[list[int]]:
        return self._ranked(queries, depth, head)[1]

    def _round_robin(
        self, vectors: Tensor, counts: list[int], k: int, depth: int, head: int | None = None
    ) -> list[list[int]]:
        """Score the full batch and its segments together, replaying ambiguous splits.

        The stable path reads at most the first ``k + 1`` entries of any list, and the
        replay uses the original depth, so ``head = k + 2`` returns the same order.
        """
        pairs = list(zip(*self._ranked(vectors, depth, head), strict=True))
        hits: list[list[int]] = []
        at = len(counts)
        for i, count in enumerate(counts):
            if not count:
                hits.append(pairs[i][1][:k])
                continue
            order = _stable_rr(pairs[i], pairs[at : at + count], k)
            if order is None:
                extra = vectors[at : at + count] @ self.matrix.T
                _, order = merge_rr(vectors[i] @ self.matrix.T, extra, depth)
            hits.append(order[:k])
            at += count
        return hits

    @torch.inference_mode()
    def search(self, texts: Sequence[str], k: int = 12, *, rr: bool = True) -> list[list[str]]:
        """Search in bounded score blocks and keep one answer per input in original order."""
        if not 0 < k <= len(self.ids):
            raise ValueError("Invalid retrieval depth")
        if self._packed is not None:
            return self._packed_search(self._packed, texts, k, rr=rr)
        output = []
        depth = min(len(self.ids), max(50, k))
        # Every use reads at most k identities and k + 1 values of a ranked list.
        # A strictly decreasing prefix of k + 2 values fixes those exactly.
        head = min(depth, k + 2)
        batched = (
            self._fixed_shapes
            and rr
            and k in (8, 12)
            and depth == 50
            and self.matrix.shape[1] == 1024
            and torch.get_float32_matmul_precision() == "highest"
            and not torch.is_autocast_enabled("cuda")
        )
        block = 512 if batched else 256
        for start in range(0, len(texts), block):
            batch = texts[start : start + block]
            parts = [segments(s) if rr else [] for s in batch]
            flat = [s for group in parts for s in group]
            # Share the last partially filled fixed-shape bucket with segments.
            # Keep the full-query prefix and the flat segment order for merge_rr.
            combine = bool(flat) and self._fixed_shapes
            encoded = _checked_queries(self._queries([*batch, *flat] if combine else batch))
            queries = encoded[: len(batch)] if combine else encoded
            if batched and flat:
                hits = self._round_robin(encoded, list(map(len, parts)), k, depth, head)
            else:
                hits = self._top(queries, depth, head)
            if flat and not batched:
                vecs = encoded[len(batch) :] if combine else _checked_queries(self._queries(flat))
                offset = 0
                for i, group in enumerate(parts):
                    if group:
                        extra = vecs[offset : offset + len(group)] @ self.matrix.T
                        _, hits[i] = merge_rr(queries[i] @ self.matrix.T, extra, depth)
                        offset += len(group)
            for text, order in zip(batch, hits, strict=True):
                ranked = dict.fromkeys([*self.written(text), *(self.ids[i] for i in order)])
                output.append(list(ranked)[:k])
        return output

    def _packed_search(self, packed: PackedIndex, texts: Sequence[str], k: int, *, rr: bool) -> list[list[str]]:
        """Fast mode: rank each query and segment once in fixed blocks, then merge the segments."""
        output = []
        depth = min(len(self.ids), max(50, k))
        for start in range(0, len(texts), 512):
            batch = texts[start : start + 512]
            parts = [segments(s) if rr else [] for s in batch]
            vectors = _checked_queries(packed.encode([*batch, *(s for group in parts for s in group)]))
            values, ranks = packed.ranked(vectors, depth)
            at = len(batch)
            for i, (text, group) in enumerate(zip(batch, parts, strict=True)):
                order = ranks[i]
                if group:
                    pieces = list(zip(values[at : at + len(group)], ranks[at : at + len(group)], strict=True))
                    _, order = merge_ranked((values[i], order), pieces, depth)
                    at += len(group)
                ranked = dict.fromkeys([*self.written(text), *(self.ids[j] for j in order)])
                output.append(list(ranked)[:k])
        return output
