"""Validate a self-contained, immutable serving bundle before deserializing weights."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import CARD_TOKENS, TAU, qcards, shared_names
from .cascade import (
    FAST_K,
    QWEN_COUNTS,
    QWEN_K,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)
from .io import Row, check_input, digest

RETRIEVER_BASE = "models/specter3-base"
MM_BASE = "models/mmBERT-base"
QWEN_BASE = "models/Qwen3-1.7B-Base"
QWEN_WEIGHTS = ("qwen.pt", "qwen2.pt")
SHARED_QWEN_BASE_WEIGHTS = "qwen_base.pt"
LOCKED = {"tau": TAU, "cards": f"qcards@{CARD_TOKENS}", "retriever_precision": "fp32+bf16"}
SUPPORTED_CARDS = ("qcards@64", "qcards-v2.1@96", "qcards-v21@96")
SAFE_MODEL_DIR = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_model_subpath(raw: object) -> str:
    """Validate a bundle model directory path of the form ``models/<safe_name>``."""
    if not isinstance(raw, str) or not raw.startswith("models/"):
        raise ValueError(f"Invalid model subpath: {raw!r}")
    name = raw[len("models/") :]
    if name in (".", "..") or not SAFE_MODEL_DIR.fullmatch(name):
        raise ValueError(f"Invalid model directory name: {raw!r}")
    return raw


def _object(pairs: list[tuple[str, object]]) -> Row:
    result: Row = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Row:
    """Read an unambiguous local JSON object before interpreting its fields."""
    check_input(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    data = json.loads(path.read_bytes(), object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return data


def _verify_files(root: Path, files: Row, required: set[str]) -> None:
    # Derive paths from the local tree, never from unverified manifest keys. Include
    # tokenizer/config files and any optional weights Transformers might discover.
    paths = {}
    for path in root.rglob("*"):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Bundle must not contain links: {path}")
        if path.is_dir() or path == root / "manifest.json":
            continue
        if not path.is_file():
            raise ValueError(f"Expected a regular bundle file: {path}")
        paths[path.relative_to(root).as_posix()] = path
    if not isinstance(files, dict) or paths.keys() != files.keys() or not required.issubset(files):
        raise ValueError("Incomplete or unexpected bundle files")
    for name, path in paths.items():
        expected = files[name]
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected) or digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    for name, path in paths.items():
        if name.startswith("models/") and name.endswith(".index.json"):
            shards = read_json(path).get("weight_map")
            if (
                not isinstance(shards, dict)
                or not shards
                or any(
                    not isinstance(s, str) or (path.parent / s) not in paths.values() or Path(s).name != s
                    for s in shards.values()
                )
            ):
                raise ValueError(f"Unverified snapshot shard: {name}")


@dataclass(frozen=True)
class Bundle:
    """Verified release metadata and explicitly supplied final-stage temperatures."""

    ror_version: str
    indexed: int
    temperatures: dict[str, float]
    shared_names: frozenset[str] | None = None
    shared_names_amp: bool = False
    cards: str = f"qcards@{CARD_TOKENS}"
    card_tokens: int = CARD_TOKENS
    qwen_bases: tuple[str, ...] = (QWEN_BASE, QWEN_BASE)
    shared_qwen_base: str | None = None
    routed_blend_weight: float = 0.0
    routing_sharpen: float = 1.0
    second_reader_band: tuple[float, float] | None = None


def validate_temperatures(temperatures: object, stages: set[str]) -> dict[str, float]:
    """Require explicit, positive, finite temperatures for all selected final stages."""
    if not isinstance(temperatures, dict) or not stages.issubset(temperatures):
        raise ValueError(f"Missing temperatures for {sorted(stages)}")
    for stage, temperature in temperatures.items():
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"Invalid temperature for {stage}")
    return temperatures


def verify(
    root: Path,
    preset: str,
    *,
    manifest_sha256: str | None,
    ror_version: str | None,
    shared_name_guard: bool | None = None,
) -> Bundle:
    """Check the complete inventory, the requested preset and the nested ROR release."""
    if preset not in QWEN_COUNTS:
        raise ValueError(f"Unknown preset: {preset}")
    path = root / "manifest.json"
    manifest = read_json(path)
    if manifest_sha256 is not None and digest(path) != manifest_sha256:
        raise ValueError("Manifest SHA-256 mismatch")
    version = manifest.get("ror_version")
    if not isinstance(version, str) or not version.strip() or (ror_version is not None and version != ror_version):
        raise ValueError("Missing or unexpected ror_version")
    for key, value in LOCKED.items():
        if key == "cards":
            cards_spec = manifest.get("cards")
            if not isinstance(cards_spec, str) or cards_spec not in SUPPORTED_CARDS:
                raise ValueError(f"Unsupported cards={cards_spec!r}")
        elif manifest.get(key) != value:
            raise ValueError(f"Expected {key}={value}")
    cards_spec = manifest["cards"]
    _, card_tokens = qcards.parse_spec(cards_spec)

    count = QWEN_COUNTS[preset]
    required = {"registry/manifest.json", "registry/index.pt", "registry/ror_rich.jsonl", "retriever.pt"}
    required.add("mmbert.pt")
    bases = [RETRIEVER_BASE, MM_BASE]
    stages = {"mmbert"}
    raw_qwen_bases = manifest.get("qwen_bases")
    if raw_qwen_bases is None:
        qwen_bases = tuple(QWEN_BASE for _ in range(max(count, 2)))
    else:
        if not isinstance(raw_qwen_bases, list) or not (1 <= len(raw_qwen_bases) <= 2):
            raise ValueError("Invalid qwen_bases metadata")
        qwen_bases = tuple(validate_model_subpath(b) for b in raw_qwen_bases)
    shared_qwen_base = manifest.get("shared_qwen_base")
    if shared_qwen_base is not None:
        if shared_qwen_base != SHARED_QWEN_BASE_WEIGHTS:
            raise ValueError(f"Invalid shared_qwen_base: {shared_qwen_base!r}")
        if count and len(set(qwen_bases[:count])) != 1:
            raise ValueError("shared_qwen_base requires identical qwen_bases for all loaded Qwen readers")
    if count:
        if len(qwen_bases) < count:
            raise ValueError("Missing qwen_bases entry for preset")
        required.update(QWEN_WEIGHTS[:count])
        if shared_qwen_base is not None:
            required.add(shared_qwen_base)
        for qb in qwen_bases[:count]:
            if qb not in bases:
                bases.append(qb)
        stages.add("qwen_pair" if count == 2 else "qwen")
    for base in bases:
        required.update((f"{base}/config.json", f"{base}/tokenizer.json"))
    temperatures = validate_temperatures(manifest.get("temperatures"), stages)
    raw_blend = manifest.get("routed_blend_weight", 0.0)
    if isinstance(raw_blend, dict):
        if not raw_blend or any(k not in ("balanced", "accurate") for k in raw_blend):
            raise ValueError(f"Invalid per-preset routed_blend_weight: {raw_blend!r}")
        for v in raw_blend.values():
            validate_routed_blend_weight(v)
        blend_w = validate_routed_blend_weight(raw_blend.get(preset, 0.0))
    else:
        blend_w = validate_routed_blend_weight(raw_blend)
    raw_sharpen = manifest.get("routing_sharpen", 1.0)
    if isinstance(raw_sharpen, dict):
        if not raw_sharpen or any(k not in ("balanced", "accurate") for k in raw_sharpen):
            raise ValueError(f"Invalid per-preset routing_sharpen: {raw_sharpen!r}")
        for v in raw_sharpen.values():
            validate_routing_sharpen(v)
        routing_a = validate_routing_sharpen(raw_sharpen.get(preset, 1.0))
    else:
        routing_a = validate_routing_sharpen(raw_sharpen)
    band2 = validate_second_reader_band(manifest.get("second_reader_band"))

    files = manifest.get("files", {})
    has_guard = "shared_name_guard" in manifest
    if has_guard:
        required.add(shared_names.FILE)
    if shared_name_guard is not None and not isinstance(shared_name_guard, bool):
        raise TypeError("Expected a boolean shared_name_guard")
    _verify_files(root, files, required)
    if not has_guard and (shared_name_guard or shared_names.FILE in files):
        raise ValueError("Missing shared-name guard metadata")
    if count == 2 and files["qwen.pt"] == files["qwen2.pt"]:
        raise ValueError("Accurate requires two distinct Qwen checkpoints")
    release = read_json(root / "registry/manifest.json")
    if release.get("ror_version") != version:
        raise ValueError("Registry ror_version mismatch")
    if release.get("checkpoint_sha256") != files["retriever.pt"]:
        raise ValueError("Registry retriever checksum mismatch")
    index_files = release.get("files")
    if not isinstance(index_files, dict) or any(
        index_files.get(name) != files[f"registry/{name}"] for name in ("index.pt", "ror_rich.jsonl")
    ):
        raise ValueError("Registry file checksum mismatch")
    indexed = release.get("indexed")
    if type(indexed) is not int or indexed < (QWEN_K if count else FAST_K):
        raise ValueError("Invalid registry size for preset")
    names = shared_names.load(root, manifest["shared_name_guard"], release) if has_guard else None
    amp = has_guard and manifest["shared_name_guard"].get("rule") == shared_names.RULE_AMP
    return Bundle(
        version,
        indexed,
        temperatures,
        None if shared_name_guard is False else names,
        amp,
        cards=cards_spec,
        card_tokens=card_tokens,
        qwen_bases=qwen_bases,
        shared_qwen_base=shared_qwen_base,
        routed_blend_weight=float(blend_w),
        routing_sharpen=float(routing_a),
        second_reader_band=band2,
    )
