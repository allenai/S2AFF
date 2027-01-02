"""Export a self-contained S2AFFV2 bundle after checking fp16 answers on 200 development rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import torch

from . import _bundle, adapters, qcards
from .cascade import FAST_K, QWEN_K, Prediction, Scores, average, blend_routed, is_uncertain, needs_second
from .io import Row, digest, rows, unique
from .reader import QWEN, Builder, Reader, Scorer, load_adapter, load_checkpoint, load_scorer
from .retriever import Index

if TYPE_CHECKING:
    from transformers import Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer


# Only these two full checkpoints are copied verbatim. Keep their published
# training metadata, but reject new fields until they have been reviewed.
_SCALAR_FIELDS = frozenset(
    [
        "base",
        "query_limit",
        "card_limit",
        "amp",
        "fold_key",
        "withdrawn",
        "seed",
        "torch",
        "transformers",
        "epochs",
        "smoke",
        "clean_provenance",
        "gold_sha256",
        "pseudo_sha256",
        "base_config_sha256",
        "base_tokenizer_sha256",
        "holdout",
        "rows",
        "passages_sha256",
        "gap_lists_sha256",
        "lr",
        "rows_per_step",
        "temperature",
        "hard_negatives",
        "token_budget",
        "name",
        "model",
        "backbone",
        "cards",
        "card_tokens",
        "readout",
        "bidir",
        "loss",
        "bce_norm",
        "label_smoothing",
        "soft_weight",
        "serving_order_prob",
        "ema_decay",
        "lists_per_step",
        "base_snapshot",
        "rich_sha256",
    ]
)


def inputs(bench: Path) -> list[Row]:
    """Keep only IDs and strings from the complete development suite."""
    path = bench / "v2/data/t2_dev.jsonl"
    if not path.is_file():
        path = bench / "dev/t2_dev.jsonl"
    data = [{"id": row["id"], "string": row["string"]} for row in rows(path)]
    if len(unique(data)) != 3278 or any(not isinstance(r["string"], str) for r in data):
        raise ValueError("Incomplete t2_dev inputs")
    return data


def _qwen_encoder(base: Path, dtype: torch.dtype) -> Qwen3Model:
    """Load a complete backbone. Transformers can otherwise initialize missing weights at random."""
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "qwen3":
        raise ValueError(f"Expected a Qwen3 base for shared export: {base}")
    cfg.use_cache = False
    encoder, info = AutoModel.from_pretrained(
        str(base),
        config=cfg,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    # A causal LM snapshot may include an unused output projection.
    unexpected = set(info["unexpected_keys"]) - {"lm_head.weight"}
    if info["missing_keys"] or info["mismatched_keys"] or unexpected or info["error_msgs"]:
        raise ValueError(f"Incompatible Qwen backbone weights in {base}: {info}")
    return encoder


def fp16_qwen(base: Path, table: qcards.Table, checkpoint: Path, device: str) -> Scorer:
    """Independently merge the original fp32 adapter for the fp16 parity reference."""
    config, weights = load_adapter(checkpoint, base)
    encoder = _qwen_encoder(base, torch.float32)
    tokenizer = _bundle.load_tokenizer(base, encoder.config.vocab_size)
    bidir = config.get("bidir", False)
    builder = Builder(QWEN, tokenizer, table, bidir=bidir)
    reader = Reader(encoder, encoder.config.hidden_size, builder.pad)
    reader.bidir = bidir
    for layer in encoder.layers:
        cast("Qwen3DecoderLayer", layer).self_attn.is_causal = not bidir
    adapters.apply(
        reader, rank=config["adapter_rank"], alpha=config["adapter_alpha"], dropout=config["adapter_dropout"]
    )
    adapters.load_trainable(reader, weights)
    adapters.merge(reader)
    return Scorer(reader, builder, device, fp16=True, budget=1024, size=8)


def predict(scorer: Scores, data: Sequence[Row]) -> Iterator[Prediction]:
    """Score bounded blocks using only the string and its candidate IDs."""
    for i in range(0, len(data), 512):
        batch = data[i : i + 512]
        lists = [r["candidates"] for r in batch]
        scores = scorer.score([r["string"] for r in batch], lists)
        for ids, probs in zip(lists, scores, strict=True):
            yield Prediction(ids, probs)


def merge_parity(before: list[Prediction], after: list[Prediction]) -> Row:
    """Measure the effect of merging on exactly 200 aligned K=12 serving predictions."""
    if (
        len(before) != 200
        or len(after) != 200
        or any(a.candidates != b.candidates or len(a.candidates) != QWEN_K for a, b in zip(before, after, strict=True))
    ):
        raise ValueError("Expected 200 aligned Qwen candidate lists at K=12")
    flips = sum(a.answer != b.answer for a, b in zip(before, after, strict=True))
    diff = max(
        abs(x - y)
        for a, b in zip(before, after, strict=True)
        for x, y in zip(a.probabilities, b.probabilities, strict=True)
    )
    return {
        "rows": len(before),
        "flips": flips,
        "max_probability_delta": diff,
        "merge": "fp32",
        "serving": "fp16",
    }


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise ValueError(f"Missing artifact: {source}")
    shutil.copyfile(source, target)


def _snapshot(models: Path, root: Path, name: str) -> None:
    dirname = name[len("models/") :]
    source = (models / dirname).resolve()
    if not source.is_relative_to(models.resolve()):
        raise ValueError(f"Model source escapes models root: {name}")
    _bundle.copy_snapshot(source, root / name)


def _check_source(config: Row, path: Path, base: Path) -> None:
    """Require a full checkpoint tied to the export backbone when a digest is available."""
    if config.get("smoke") or config.get("holdout") is not None or config.get("clean_provenance") is False:
        raise ValueError(f"Not a full serving checkpoint: {path}")
    _bundle.check_backbone(config, base)


def _sample(root: Path, bench: Path, table: qcards.Table, device: str, indexed: int) -> list[Row]:
    """Rank a reproducible sample once with the exported index. Discard all labels."""
    index = Index.load(root / _bundle.RETRIEVER_BASE, root / "retriever.pt", root / "registry", device)
    if len(index.ids) != indexed or index.known != table.meta.keys():
        raise ValueError("Registry coverage differs from index or release manifest")
    sample = random.Random(0).sample(inputs(bench), 200)
    lists = index.search([r["string"] for r in sample], QWEN_K, rr=True)
    return [
        {"id": row["id"], "string": row["string"], "candidates": ids} for row, ids in zip(sample, lists, strict=True)
    ]


def _require_parity(name: str, before: list[Prediction], after: list[Prediction]) -> Row:
    result = merge_parity(before, after)
    if result["flips"]:
        raise ValueError(f"{name}: {result['flips']}/200 fp16 answers changed after merging")
    return result


def _export_shared_base(source: Path, dest: Path) -> None:
    """Save a single frozen fp16 Qwen encoder for shared-backbone LoRA serving."""
    encoder = _qwen_encoder(source, torch.float16)
    if not all(torch.isfinite(p).all().item() for p in encoder.parameters()):
        raise ValueError(f"Nonfinite shared base weights: {source}")
    plain = {
        "model": QWEN,
        "base_config_sha256": digest(source / "config.json"),
    }
    with dest.open("xb") as stream:
        torch.save({"config": plain, "encoder": encoder.state_dict()}, stream)


def _export_shared_adapter(base: Path, checkpoint: Path, dest: Path, *, bidir: bool) -> None:
    """Save a compact fp16 LoRA adapter (+ fp32 classification head) referencing ``qwen_base.pt``."""
    config, adapter = load_adapter(checkpoint, base)
    _check_source(config, checkpoint, base)
    if config.get("bidir", False) is not bidir:
        raise ValueError("Expected bidirectional then causal Qwen adapters")
    compact: dict[str, torch.Tensor] = {}
    for key, tensor in adapter.items():
        cast_t = tensor.float() if key.startswith("head.") else tensor.half()
        if not torch.isfinite(cast_t).all().item():
            raise ValueError(f"Nonfinite adapter tensor {key}: {checkpoint}")
        compact[key] = cast_t
    plain = {
        key: config[key]
        for key in (
            "model",
            "readout",
            "cards",
            "card_tokens",
            "adapter",
            "adapter_rank",
            "adapter_alpha",
            "adapter_dropout",
        )
    }
    plain["base_config_sha256"] = digest(base / "config.json")
    if config.get("bidir"):
        plain["bidir"] = True
    with dest.open("xb") as stream:
        torch.save({"config": plain, "adapter": compact}, stream)


def _decisions(
    preset: str, fast: list[Prediction], readers: list[list[Prediction]]
) -> list[tuple[bool, bool, list[str]]]:
    """Replay the preset on aligned scores and retain second-reader calls as well as final IDs."""
    routing: Row = _bundle.ROUTING
    band = tuple(routing["second_reader_band"])
    weight = routing["routed_blend_weight"][preset]
    sharpen = routing["routing_sharpen"][preset]
    decisions = []
    for mm, first, *rest in zip(fast, *readers, strict=True):
        if not is_uncertain(mm, sharpen):
            decisions.append((False, False, mm.answer))
            continue
        second = preset == "accurate" and needs_second(first, band)
        prediction = average((first, rest[0])) if second else first
        decisions.append((True, second, blend_routed(prediction, mm, weight).answer))
    return decisions


def _readers_shared(
    args: argparse.Namespace, root: Path, table: qcards.Table, data: list[Row], fast: list[Prediction]
) -> Row:
    """Verify the exported adapters and their mean against independently merged fp16 readers."""
    hashes = [digest(p) for p in args.qwen]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Expected distinct Qwen adapters")
    qbase = _bundle.QWEN_BASE
    source = args.models / Path(qbase).name
    base_dest = root / _bundle.SHARED_QWEN_BASE_WEIGHTS
    _export_shared_base(source, base_dest)

    adapter_dests: list[Path] = []
    originals: list[list[Prediction]] = []
    for name, adapter, sha in zip(_bundle.QWEN_WEIGHTS, args.qwen, hashes, strict=True):
        dest = root / name
        _export_shared_adapter(source, adapter, dest, bidir=name == "qwen.pt")
        adapter_dests.append(dest)
        originals.append(list(predict(fp16_qwen(source, table, adapter, args.device), data)))
        if digest(adapter) != sha:
            raise ValueError("Qwen adapter changed during export")

    pairs = Reader.load_shared(
        root / qbase,
        base_dest,
        table,
        adapter_dests,
        args.device,
        fp16=True,
    )
    checks: Row = {}
    shared_preds: list[list[Prediction]] = []
    for name, sha, before, (reader, builder) in zip(_bundle.QWEN_WEIGHTS, hashes, originals, pairs, strict=True):
        scorer = Scorer(reader, builder, args.device, fp16=True, budget=1024, size=8)
        after = list(predict(scorer, data))
        checks[name] = _require_parity(name, before, after) | {"adapter_sha256": sha, "shared_base": True}
        shared_preds.append(after)
    checks["qwen_pair"] = _require_parity(
        "qwen_pair",
        [average(rows) for rows in zip(*originals, strict=True)],
        [average(rows) for rows in zip(*shared_preds, strict=True)],
    )
    accurate = _decisions("accurate", fast, shared_preds)
    if _decisions("accurate", fast, originals) != accurate:
        raise ValueError("Accurate routing or answers changed after export")

    # Release the shared pair before loading the single-adapter model. Balanced
    # merges into a reduced-precision backbone and has different rounding.
    del pairs, reader, scorer
    [(reader, builder)] = Reader.load_shared(root / qbase, base_dest, table, adapter_dests[:1], args.device, fp16=True)
    merged = list(predict(Scorer(reader, builder, args.device, fp16=True, budget=1024, size=8), data))
    single = _require_parity("Balanced (merged)", originals[0], merged)
    balanced = _decisions("balanced", fast, [merged])
    if _decisions("balanced", fast, originals[:1]) != balanced:
        raise ValueError("Balanced answers changed after blending")
    # Keep diagnostics separate from the published verification format.
    logging.getLogger(__name__).info(
        "Balanced merged FP16 flips=%d/%d max_probability_delta=%.8g routed=%d. Accurate routed=%d second_reader=%d.",
        single["flips"],
        single["rows"],
        single["max_probability_delta"],
        sum(first for first, _, _ in balanced),
        sum(first for first, _, _ in accurate),
        sum(second for _, second, _ in accurate),
    )
    return checks


def _serving_field(name: str, value: object) -> bool:
    if name == "spec":
        return isinstance(value, dict) and value.keys() == {"revision"} and isinstance(value["revision"], str)
    if name == "train_shas":
        return isinstance(value, dict) and all(
            isinstance(k, str) and isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for k, v in value.items()
        )
    if name == "list_sizes":
        return isinstance(value, (tuple, list)) and all(type(n) is int for n in value)
    return name in _SCALAR_FIELDS and (value is None or type(value) in (int, float, bool, str))


def _check_model(path: Path, base: Path) -> None:
    state = load_checkpoint(path, "model")
    _check_source(state["config"], path, base)
    if (
        state.keys() - {"config", "step", "model"}
        or type(state.get("step", 0)) is not int
        or any(not _serving_field(k, v) for k, v in state["config"].items())
    ):
        raise ValueError(f"Unexpected training state or metadata in serving checkpoint: {path}")
    for key, weight in state["model"].items():
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"Expected only tensors in model checkpoint: {path}")
        if not torch.isfinite(weight).all().item():
            raise ValueError(f"Nonfinite weights in {path.name}: {key}")


def _stage(args: argparse.Namespace, root: Path) -> Row:
    temperatures = _bundle.validate_temperatures(_bundle.read_json(args.temperatures), {"mmbert", "qwen", "qwen_pair"})
    registry = root / "registry"
    release = _bundle.stage_registry(args.release, root)
    if release["checkpoint_sha256"] != args.retriever_sha256:
        raise ValueError("Registry does not match the certified retriever SHA-256")
    retriever = root / "retriever.pt"
    _copy(args.retriever, retriever)
    if digest(retriever) != args.retriever_sha256:
        raise ValueError("Certified retriever SHA-256 mismatch")
    for name in (_bundle.RETRIEVER_BASE, _bundle.MM_BASE, _bundle.QWEN_BASE):
        _snapshot(args.models, root, name)
    _check_model(retriever, root / _bundle.RETRIEVER_BASE)
    mm = root / "mmbert.pt"
    _copy(args.mm, mm)
    _check_model(mm, root / _bundle.MM_BASE)
    table = qcards.Table(registry / "ror_rich.jsonl")
    data = _sample(root, args.bench, table, args.device, release["indexed"])
    fast_data = [r | {"candidates": r["candidates"][:FAST_K]} for r in data]
    fast = list(predict(load_scorer(root / _bundle.MM_BASE, table, mm, args.device), fast_data))
    checks = _readers_shared(args, root, table, data, fast)
    verification = {
        "suite": "t2_dev",
        "seed": 0,
        "rows": len(data),
        "k": QWEN_K,
        "rr": True,
        "sample_sha256": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": str(torch.__version__),
        "readers": checks,
    }
    manifest: Row = {
        **_bundle.LOCKED,
        **_bundle.ROUTING,
        "ror_version": release["ror_version"],
        "shared_name_guard": release["shared_name_guard"],
        "temperatures": temperatures,
        "verification": verification,
        "files": {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
    _bundle.verify(root, "accurate", manifest_sha256=None, ror_version=release["ror_version"])
    return {"manifest_sha256": digest(path), "ror_version": release["ror_version"], "verification": verification}


def run(args: argparse.Namespace) -> Row:
    """Publish only a fully checked bundle, without modifying an existing destination."""
    if len(args.qwen) != 2:
        raise ValueError("Supply two --qwen adapters, bidirectional then causal")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for fp16 merge verification")
    out: Path = args.out
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Use a new bundle directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent.resolve()) as work:
        root = Path(work) / "bundle"
        report = _stage(args, root)
        root.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="Directory containing the three local snapshots")
    parser.add_argument("--retriever", type=Path, required=True, help="Full fp32 SPECTER3 checkpoint")
    parser.add_argument("--retriever-sha256", required=True, help="Independent pin from retriever certification")
    parser.add_argument("--release", type=Path, required=True, help="Matching ROR release with index.pt")
    parser.add_argument("--mm", type=Path, required=True, help="Full mmBERT weights")
    parser.add_argument(
        "--qwen", type=Path, required=True, action="append", help="LoRA adapter, supply bidirectional then causal"
    )
    parser.add_argument("--temperatures", type=Path, required=True, help="JSON object of final-stage temperatures")
    parser.add_argument(
        "--bench", type=Path, required=True, help="Development inputs under v2/data/ or the public dev/ directory"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="Device for the mandatory fp16 check")
    parser.add_argument("--out", type=Path, required=True, help="New local bundle directory")
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
