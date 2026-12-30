"""Validate a self-contained, immutable serving bundle before deserializing weights."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import CARD_TOKENS, TAU, shared_names
from .cascade import (
    QWEN_COUNTS,
    QWEN_K,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)
from .io import Row, check_input, digest

RETRIEVER_BASE = "models/specter3-base"
MM_BASE = "models/mmBERT-base"
QWEN_BASE = "models/Qwen3-4B-Base"
QWEN_WEIGHTS = ("qwen.pt", "qwen2.pt")
SHARED_QWEN_BASE_WEIGHTS = "qwen_base.pt"
LOCKED = {
    "version": "2.1.0",
    "tau": TAU,
    "cards": f"qcards-v2.1@{CARD_TOKENS}",
    "retriever_precision": "fp32+bf16",
    "qwen_bases": [QWEN_BASE, QWEN_BASE],
    "shared_qwen_base": SHARED_QWEN_BASE_WEIGHTS,
}
ROUTING = {
    "routed_blend_weight": {"balanced": 0.25, "accurate": 0.0},
    "routing_sharpen": {"balanced": 1.5, "accurate": 1.1},
    "second_reader_band": [0.1, 0.9],
}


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
    shared_names: frozenset[str] | None
    routed_blend_weight: float
    routing_sharpen: float
    second_reader_band: tuple[float, float]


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
        if manifest.get(key) != value:
            raise ValueError(f"Expected {key}={value}")
    temperatures = validate_temperatures(manifest.get("temperatures"), {"mmbert", "qwen", "qwen_pair"})
    for key, validate in (
        ("routed_blend_weight", validate_routed_blend_weight),
        ("routing_sharpen", validate_routing_sharpen),
    ):
        values = manifest.get(key)
        if not isinstance(values, dict) or values.keys() != {"balanced", "accurate"}:
            raise ValueError(f"Invalid per-preset {key}: {values!r}")
        for value in values.values():
            validate(value)
    band = validate_second_reader_band(manifest.get("second_reader_band"))
    if "shared_name_guard" not in manifest:
        raise ValueError("Missing shared-name guard metadata")
    if shared_name_guard is not None and not isinstance(shared_name_guard, bool):
        raise TypeError("Expected a boolean shared_name_guard")
    required = {
        "registry/manifest.json",
        "registry/index.pt",
        "registry/ror_rich.jsonl",
        "retriever.pt",
        "mmbert.pt",
        *QWEN_WEIGHTS,
        SHARED_QWEN_BASE_WEIGHTS,
        shared_names.FILE,
    }
    for base in (RETRIEVER_BASE, MM_BASE, QWEN_BASE):
        required.update((f"{base}/config.json", f"{base}/tokenizer.json"))
    files = manifest.get("files", {})
    _verify_files(root, files, required)
    if files["qwen.pt"] == files["qwen2.pt"]:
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
    if type(indexed) is not int or indexed < QWEN_K:
        raise ValueError("Invalid registry size for preset")
    names = shared_names.load(root, manifest["shared_name_guard"], release)
    return Bundle(
        version,
        indexed,
        temperatures,
        None if shared_name_guard is False else names,
        routed_blend_weight=manifest["routed_blend_weight"].get(preset, 0.0),
        routing_sharpen=manifest["routing_sharpen"].get(preset, 1.0),
        second_reader_band=band,
    )
