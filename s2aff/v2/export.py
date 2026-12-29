"""Export a self-contained S2AFFV2 bundle after checking fp16 answers on 200 development rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import _bundle, adapters, qcards, shared_names
from .cascade import (
    QWEN_K,
    Prediction,
    average,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)
from .eval import inputs
from .io import Row, check_input, digest
from .lists import load_index
from .predict import fp16_qwen, merge_parity, predict
from .reader import MMBERT, QWEN, Reader, Scorer

# All serving weights are in the three or four top-level checkpoints. In particular,
# the original Qwen backbone is needed only on the machine performing the merge.
_SNAPSHOT_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
)


def _copy(source: Path, target: Path) -> None:
    check_input(source)
    if not source.is_file():
        raise ValueError(f"Missing artifact: {source}")
    shutil.copyfile(source, target)


def _snapshot(models: Path, root: Path, name: str) -> None:
    _bundle.validate_model_subpath(name)
    dirname = name[len("models/") :]
    source = (models / dirname).resolve()
    if not source.is_relative_to(models.resolve()):
        raise ValueError(f"Model source escapes models root: {name}")
    dest = (root / name).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise ValueError(f"Model destination escapes staging root: {name}")
    dest.mkdir(parents=True)
    for filename in _SNAPSHOT_FILES:
        if filename in ("config.json", "tokenizer.json") or (source / filename).is_file():
            _copy(source / filename, dest / filename)


def _checkpoint(path: Path, base: Path, *, adapter: bool = False) -> Row:
    """Check checkpoint role and available provenance before instantiating the model."""
    check_input(path)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=os.name != "nt")
    role = "adapter" if adapter else "model"
    if (
        not isinstance(state, dict)
        or state.keys() & {"model", "adapter"} != {role}
        or not isinstance(state.get("config"), dict)
    ):
        del state
        raise ValueError(f"Expected {'LoRA adapter' if adapter else 'full weights'}: {path}")
    config = state["config"]
    del state
    if config.get("smoke") or config.get("holdout") is not None or config.get("clean_provenance") is False:
        raise ValueError(f"Not a full serving checkpoint: {path}")
    if "base_config_sha256" in config and config["base_config_sha256"] != digest(base / "config.json"):
        raise ValueError(f"Backbone configuration mismatch: {path}")
    return config


def _sample(root: Path, bench: Path, table: qcards.Table, device: str, indexed: int) -> list[Row]:
    """Rank a reproducible sample once with the exported index. Discard all labels."""
    index = load_index(root / _bundle.RETRIEVER_BASE, root / "retriever.pt", root / "registry", device, None)
    if len(index.ids) != indexed or index.known != table.meta.keys():
        raise ValueError("Registry coverage differs from index or release manifest")
    sample = random.Random(0).sample(inputs(bench, "t2_dev"), 200)
    lists = index.search([r["string"] for r in sample], QWEN_K, rr=True)
    return [
        {"id": row["id"], "string": row["string"], "candidates": ids} for row, ids in zip(sample, lists, strict=True)
    ]


def _merge(base: Path, checkpoint: Path, table: qcards.Table, dest: Path, *, card_tokens: int) -> None:
    """Merge fp32 LoRA weights, then store a plain fp16 encoder and the fp32 head."""
    config = _checkpoint(checkpoint, base, adapter=True)
    reader, _ = Reader.load(QWEN, base, table, checkpoint, merge=True, card_tokens=card_tokens)
    if any(isinstance(layer, adapters.LoRALinear) for layer in reader.modules()) or any(
        p.dtype != torch.float32 for p in reader.parameters()
    ):
        raise ValueError("Expected a fully merged fp32 Qwen reader")
    reader.encoder.half()
    if not all(torch.isfinite(p).all().item() for p in reader.parameters()):
        raise ValueError("Nonfinite merged reader weights")
    plain = {key: config[key] for key in ("model", "readout", "cards", "card_tokens")}
    if config.get("bidir"):
        plain["bidir"] = True
    with dest.open("xb") as stream:
        torch.save({"config": plain, "model": reader.state_dict()}, stream)


def _require_parity(name: str, before: list[Prediction], after: list[Prediction]) -> Row:
    result = merge_parity(before, after)
    if result["flips"]:
        raise ValueError(f"{name}: {result['flips']}/200 fp16 answers changed after merging")
    return result


def _qwen_base_paths(args: argparse.Namespace) -> list[str]:
    raw = getattr(args, "qwen_base", None) or []
    if not raw:
        return [_bundle.QWEN_BASE for _ in args.qwen]
    if len(raw) == 1:
        raw = [raw[0]] * len(args.qwen)
    if len(raw) != len(args.qwen):
        raise ValueError("Supply one --qwen-base or one per --qwen adapter")
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str) or "\\" in item:
            raise ValueError(f"Invalid --qwen-base value: {item!r}")
        candidate = item if item.startswith("models/") else f"models/{item}"
        normalized.append(_bundle.validate_model_subpath(candidate))
    return normalized


def _export_shared_base(source: Path, dest: Path) -> None:
    """Save a single frozen fp16 Qwen encoder for shared-backbone LoRA serving."""
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "qwen3":
        raise ValueError(f"Expected a Qwen3 base for shared export: {source}")
    cfg.use_cache = False
    encoder = AutoModel.from_pretrained(
        str(source),
        config=cfg,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    if not all(torch.isfinite(p).all().item() for p in encoder.parameters()):
        raise ValueError(f"Nonfinite shared base weights: {source}")
    plain = {
        "model": QWEN,
        "base_config_sha256": digest(source / "config.json"),
    }
    with dest.open("xb") as stream:
        torch.save({"config": plain, "encoder": encoder.state_dict()}, stream)


def _export_shared_adapter(base: Path, checkpoint: Path, dest: Path) -> None:
    """Save a compact fp16 LoRA adapter (+ fp32 classification head) referencing ``qwen_base.pt``."""
    config = _checkpoint(checkpoint, base, adapter=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=os.name != "nt")
    adapter = state["adapter"]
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


def _readers_shared(
    args: argparse.Namespace, root: Path, table: qcards.Table, data: list[Row], qwen_bases: list[str], card_tokens: int
) -> Row:
    """Export one shared fp16 Qwen base + compact adapters, verifying 0/200 parity vs fp32-merged fp16."""
    if len(set(qwen_bases)) != 1:
        raise ValueError("--shared-qwen-base requires identical --qwen-base across all Qwen adapters")
    hashes = [digest(p) for p in args.qwen]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Expected distinct Qwen adapters")
    qbase = qwen_bases[0]
    source = args.models / Path(qbase).name
    base_dest = root / _bundle.SHARED_QWEN_BASE_WEIGHTS
    _export_shared_base(source, base_dest)

    adapter_dests: list[Path] = []
    originals: list[list[Prediction]] = []
    for name, adapter, sha in zip(_bundle.QWEN_WEIGHTS[: len(hashes)], args.qwen, hashes, strict=True):
        dest = root / name
        _export_shared_adapter(source, adapter, dest)
        adapter_dests.append(dest)
        originals.append(
            list(predict(fp16_qwen(source, table, adapter, args.device, merge=True, card_tokens=card_tokens), data))
        )
        if digest(adapter) != sha:
            raise ValueError("Qwen adapter changed during export")

    cuda = args.device == "cuda"
    pairs = Reader.load_shared(
        root / qbase,
        base_dest,
        table,
        adapter_dests,
        args.device,
        fp16=cuda,
        card_tokens=card_tokens,
    )
    checks: Row = {}
    shared_preds: list[list[Prediction]] = []
    for name, sha, before, (reader, builder) in zip(
        _bundle.QWEN_WEIGHTS[: len(hashes)], hashes, originals, pairs, strict=True
    ):
        scorer = Scorer(reader, builder, args.device, fp16=cuda, budget=1024, size=8)
        after = list(predict(scorer, data))
        checks[name] = _require_parity(name, before, after) | {"adapter_sha256": sha, "shared_base": True}
        shared_preds.append(after)
    if len(hashes) == 2:
        checks["qwen_pair"] = _require_parity(
            "qwen_pair",
            [average(rows) for rows in zip(*originals, strict=True)],
            [average(rows) for rows in zip(*shared_preds, strict=True)],
        )
    return checks


def _readers(
    args: argparse.Namespace, root: Path, table: qcards.Table, data: list[Row], qwen_bases: list[str], card_tokens: int
) -> Row:
    """Load one encoder at a time and compare the actual serialized outputs to the adapters."""
    hashes = [digest(p) for p in args.qwen]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Expected distinct Qwen adapters")
    checks: Row = {}
    originals: list[list[Prediction]] = []
    merged: list[list[Prediction]] = []
    for name, adapter, sha, qbase in zip(
        _bundle.QWEN_WEIGHTS[: len(hashes)], args.qwen, hashes, qwen_bases, strict=True
    ):
        source = args.models / Path(qbase).name
        path = root / name
        _merge(source, adapter, table, path, card_tokens=card_tokens)
        before = list(
            predict(fp16_qwen(source, table, adapter, args.device, merge=False, card_tokens=card_tokens), data)
        )
        after = list(
            predict(fp16_qwen(root / qbase, table, path, args.device, merge=False, card_tokens=card_tokens), data)
        )
        if digest(adapter) != sha:
            raise ValueError("Qwen adapter changed during export")
        checks[name] = _require_parity(name, before, after) | {"adapter_sha256": sha}
        originals.append(before)
        merged.append(after)
    if len(hashes) == 2:
        checks["qwen_pair"] = _require_parity(
            "qwen_pair",
            [average(rows) for rows in zip(*originals, strict=True)],
            [average(rows) for rows in zip(*merged, strict=True)],
        )
    return checks


def _stage(args: argparse.Namespace, root: Path) -> Row:
    cards_spec = getattr(args, "cards", None) or _bundle.LOCKED["cards"]
    qwen_bases = _qwen_base_paths(args)
    raw_blend = getattr(args, "routed_blend_weight", 0.0)
    blend_w = validate_routed_blend_weight(0.0 if raw_blend is None else raw_blend)
    bal_w = getattr(args, "routed_blend_weight_balanced", None)
    acc_w = getattr(args, "routed_blend_weight_accurate", None)
    per_preset_blend: dict[str, float] | None = None
    if bal_w is not None or acc_w is not None:
        per_preset_blend = {
            "balanced": validate_routed_blend_weight(blend_w if bal_w is None else bal_w),
            "accurate": validate_routed_blend_weight(blend_w if acc_w is None else acc_w),
        }
    raw_sharpen = getattr(args, "routing_sharpen", 1.0)
    routing_a = validate_routing_sharpen(1.0 if raw_sharpen is None else raw_sharpen)
    bal_a = getattr(args, "routing_sharpen_balanced", None)
    acc_a = getattr(args, "routing_sharpen_accurate", None)
    per_preset_sharpen: dict[str, float] | None = None
    if bal_a is not None or acc_a is not None:
        per_preset_sharpen = {
            "balanced": validate_routing_sharpen(routing_a if bal_a is None else bal_a),
            "accurate": validate_routing_sharpen(routing_a if acc_a is None else acc_a),
        }
    band2 = validate_second_reader_band(getattr(args, "second_reader_band", None))
    tiers = {"mmbert", "qwen"}
    if len(args.qwen) == 2:
        tiers.add("qwen_pair")
    temperatures = _bundle.validate_temperatures(_bundle.read_json(args.temperatures), tiers)
    registry = root / "registry"
    registry.mkdir(parents=True)
    for filename in ("manifest.json", "index.pt", "ror_rich.jsonl"):
        _copy(args.release / filename, registry / filename)
    release = _bundle.read_json(registry / "manifest.json")
    if release["checkpoint_sha256"] != args.retriever_sha256:
        raise ValueError("Registry does not match the certified retriever SHA-256")
    guard = shared_names.build(root, args.bench, release, amp=bool(getattr(args, "amp", False)))
    for filename in ("index.pt", "ror_rich.jsonl"):
        if release["files"][filename] != digest(registry / filename):
            raise ValueError(f"Registry checksum mismatch: {filename}")
    retriever = root / "retriever.pt"
    _copy(args.retriever, retriever)
    if digest(retriever) != args.retriever_sha256:
        raise ValueError("Certified retriever SHA-256 mismatch")
    snap_names = list(dict.fromkeys([_bundle.RETRIEVER_BASE, _bundle.MM_BASE, *qwen_bases]))
    for name in snap_names:
        _snapshot(args.models, root, name)
    _checkpoint(retriever, root / _bundle.RETRIEVER_BASE)
    mm = root / "mmbert.pt"
    _copy(args.mm, mm)
    _checkpoint(mm, root / _bundle.MM_BASE)
    table, card_tokens = qcards.load_table(registry / "ror_rich.jsonl", cards_spec)
    Reader.load(MMBERT, root / _bundle.MM_BASE, table, mm, card_tokens=card_tokens)
    data = _sample(root, args.bench, table, args.device, release["indexed"])
    shared_base = bool(getattr(args, "shared_qwen_base", False))
    if shared_base:
        checks = _readers_shared(args, root, table, data, qwen_bases, card_tokens)
    else:
        checks = _readers(args, root, table, data, qwen_bases, card_tokens)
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
        "cards": cards_spec,
        "ror_version": release["ror_version"],
        "shared_name_guard": guard,
        "temperatures": temperatures,
        "verification": verification,
        "files": {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()},
    }
    if any(b != _bundle.QWEN_BASE for b in qwen_bases):
        manifest["qwen_bases"] = qwen_bases
    if shared_base:
        manifest["shared_qwen_base"] = _bundle.SHARED_QWEN_BASE_WEIGHTS
    if per_preset_blend is not None:
        manifest["routed_blend_weight"] = per_preset_blend
    elif blend_w > 0.0:
        manifest["routed_blend_weight"] = blend_w
    if per_preset_sharpen is not None:
        manifest["routing_sharpen"] = per_preset_sharpen
    elif routing_a != 1.0:
        manifest["routing_sharpen"] = routing_a
    if band2 is not None:
        manifest["second_reader_band"] = list(band2)
    version = getattr(args, "version", None)
    if version:
        manifest["version"] = version
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
    preset = "accurate" if len(args.qwen) == 2 else "balanced"
    _bundle.verify(root, preset, manifest_sha256=None, ror_version=release["ror_version"])
    return {"manifest_sha256": digest(path), "ror_version": release["ror_version"], "verification": verification}


def run(args: argparse.Namespace) -> Row:
    """Publish only a fully checked bundle, without modifying an existing destination."""
    if not 1 <= len(args.qwen) <= 2:
        raise ValueError("Supply one or two --qwen adapters")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for fp16 merge verification")
    out: Path = args.out
    check_input(out / "manifest.json")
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
    parser.add_argument("--qwen", type=Path, required=True, action="append", help="LoRA adapter, repeat for a pair")
    parser.add_argument("--temperatures", type=Path, required=True, help="JSON object of final-stage temperatures")
    parser.add_argument(
        "--bench", type=Path, required=True, help="Benchmark root with t2_dev, the source ROR dump and company_main.tsv"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="Device for the mandatory fp16 check")
    parser.add_argument(
        "--amp", action="store_true", help="Build shared_names.json with guard-v3/shared-amp (&/+ normalization)"
    )
    parser.add_argument("--cards", default=None, help="Card specification (e.g. qcards@64 or qcards-v2.1@96)")
    parser.add_argument(
        "--qwen-base",
        action="append",
        default=None,
        help="Qwen base dir name under --models, repeat for heterogeneous pair",
    )
    parser.add_argument(
        "--shared-qwen-base",
        action="store_true",
        help="Export one shared fp16 qwen_base.pt + compact unmerged LoRA adapters (saves ~7.1 GiB VRAM & disk)",
    )
    parser.add_argument(
        "--routed-blend-weight", type=float, default=0.0, help="Stage-1 mmBERT logit blend weight on routed rows"
    )
    parser.add_argument("--routed-blend-weight-balanced", type=float, default=None)
    parser.add_argument("--routed-blend-weight-accurate", type=float, default=None)
    parser.add_argument(
        "--routing-sharpen",
        type=float,
        default=1.0,
        help="Optional routing-only Stage-1 mmBERT logit sharpening factor (default 1.0)",
    )
    parser.add_argument("--routing-sharpen-balanced", type=float, default=None)
    parser.add_argument("--routing-sharpen-accurate", type=float, default=None)
    parser.add_argument(
        "--second-reader-band",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="Optional first-Qwen uncertainty band gating the second Qwen reader in Accurate",
    )
    parser.add_argument("--version", default=None, help="Optional bundle release version string (e.g. 2.1.0)")
    parser.add_argument("--out", type=Path, required=True, help="New local bundle directory")
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
