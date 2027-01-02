"""Validate a self-contained, immutable serving bundle before deserializing weights."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import CARD_TOKENS, TAU, shared_names
from .cascade import (
    QWEN_COUNTS,
    QWEN_K,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)
from .io import Row, digest

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

RETRIEVER_BASE = "models/specter3-base"
MM_BASE = "models/mmBERT-base"
QWEN_BASE = "models/Qwen3-4B-Base"
QWEN_WEIGHTS = ("qwen.pt", "qwen2.pt")
SHARED_QWEN_BASE_WEIGHTS = "qwen_base.pt"
SNAPSHOT_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
)
REGISTRY_FILES = ("manifest.json", "index.pt", "ror_rich.jsonl")
# The original release predates the registry-level snapshot and shared-name
# checksums. Its trusted root already pins all of these exact bytes.
PUBLISHED_MANIFEST = "9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21"
PUBLISHED_INDEX = "830ae18d3ada2e545cfd0f7df74f888dbc5010d58155413ed87c4ad9f6f5c192"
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


def _json_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    return path.read_bytes()


def read_json(path: Path) -> Row:
    """Read an unambiguous local JSON object before interpreting its fields."""
    return _parse_json(_json_bytes(path), path)


def _parse_json(content: bytes, path: Path) -> Row:
    data = json.loads(content, object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return data


def copy_snapshot(source: Path, dest: Path) -> None:
    """Copy the local configuration and tokenizer assets used to build and query an index."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOT_FILES:
        path = source / name
        if path.is_file():
            shutil.copyfile(path, dest / name)
        elif name in ("config.json", "tokenizer.json"):
            raise ValueError(f"Missing snapshot file: {path}")


def check_snapshot(index_files: Row, snapshot: dict[str, str]) -> None:
    """Require the complete tokenizer and encoder configuration captured at index build."""
    expected = {name: index_files[name] for name in SNAPSHOT_FILES if name in index_files}
    if not {"config.json", "tokenizer.json"}.issubset(expected) or expected != snapshot:
        raise ValueError("Retriever snapshot differs from registry build. Rebuild the index with this snapshot.")


def load_tokenizer(base: Path, vocab_size: int) -> PreTrainedTokenizerBase:
    """Check all token IDs against the embedding rows, including tokens absent from the parity sample."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    # Token IDs can have gaps. get_vocab includes added tokens for fast tokenizers.
    ids = tokenizer.get_vocab().values()
    if (
        not ids
        or min(ids) < 0
        or max(ids) >= vocab_size
        or any(not 0 <= i < vocab_size for i in tokenizer.all_special_ids)
    ):
        raise ValueError(f"Out-of-range token ID for {vocab_size} embedding rows: {base}")
    return tokenizer


def check_backbone(config: Row, base: Path) -> None:
    """Honor the source checkpoint's config and tokenizer pins when provided."""
    for field, filename, label in (
        ("base_config_sha256", "config.json", "configuration"),
        ("base_tokenizer_sha256", "tokenizer.json", "tokenizer"),
    ):
        if field in config and config[field] != digest(base / filename):
            raise ValueError(f"Backbone {label} mismatch: {base}")


def stage_registry(source: Path, root: Path) -> Row:
    """Stage exactly the index, reader table and abstention policy from one registry build."""
    registry = root / "registry"
    registry.mkdir(parents=True)
    for name in REGISTRY_FILES:
        shutil.copyfile(source / name, registry / name)
    release = read_json(registry / "manifest.json")
    for name in ("index.pt", "ror_rich.jsonl"):
        if release["files"][name] != digest(registry / name):
            raise ValueError(f"Registry checksum mismatch: {name}")
    guard = source / shared_names.FILE
    # A refreshed serving bundle stores the bound guard beside its registry.
    if not guard.is_file() and source.name == "registry":
        guard = source.parent / shared_names.FILE
    if not guard.is_file() or release["files"].get(shared_names.FILE) != digest(guard):
        raise ValueError("Missing or mismatched shared-name guard. Rebuild the registry.")
    shutil.copyfile(guard, root / shared_names.FILE)
    return release


def _verify_files(root: Path, files: Row, required: set[str], preset: str) -> dict[str, str]:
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
    if not isinstance(files, dict) or not files:
        raise ValueError("Expected a manifest mapping of bundle files to SHA-256 digests")
    # A Fast-only download keeps the published manifest and its external pin intact.
    # Never accept a partial checkpoint set or skip a checksum for a file on disk.
    omitted: set[str] = set()
    if preset == "fast" and SHARED_QWEN_BASE_WEIGHTS not in paths:
        omitted = {SHARED_QWEN_BASE_WEIGHTS, *QWEN_WEIGHTS}
        if not any(name.startswith(f"{QWEN_BASE}/") for name in paths):
            omitted.update(f"{QWEN_BASE}/{name}" for name in SNAPSHOT_FILES)
    expected_paths = files.keys() - omitted
    missing = (required - files.keys()) | (expected_paths - paths.keys())
    extra = paths.keys() - expected_paths
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            detail.append(f"unexpected {', '.join(sorted(extra))}")
        if preset != "fast" and SHARED_QWEN_BASE_WEIGHTS in missing:
            detail.append('use preset="fast" for a Fast-only download or download all Qwen files')
        raise ValueError("Incomplete or unexpected bundle files: " + ". ".join(detail))
    for name, expected in files.items():
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid SHA-256: {name}")
        if name in paths and digest(paths[name]) != expected:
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
    return {name: files[name] for name in paths}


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
    root: Path
    manifest: Row
    files: dict[str, str]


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
    content = _json_bytes(path)
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if manifest_sha256 is not None and actual_sha256 != manifest_sha256:
        raise ValueError("Manifest SHA-256 mismatch")
    manifest = _parse_json(content, path)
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
    verified_files = _verify_files(root, files, required, preset)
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
    if actual_sha256 != PUBLISHED_MANIFEST:
        check_snapshot(
            index_files,
            {
                key.removeprefix(f"{RETRIEVER_BASE}/"): sha
                for key, sha in files.items()
                if key.startswith(f"{RETRIEVER_BASE}/")
            },
        )
        if (
            release.get("shared_name_guard") != manifest["shared_name_guard"]
            or index_files.get(shared_names.FILE) != files[shared_names.FILE]
        ):
            raise ValueError("Registry shared-name guard mismatch")
    return Bundle(
        version,
        indexed,
        temperatures,
        None if shared_name_guard is False else names,
        routed_blend_weight=manifest["routed_blend_weight"].get(preset, 0.0),
        routing_sharpen=manifest["routing_sharpen"].get(preset, 1.0),
        second_reader_band=band,
        root=root,
        manifest=manifest,
        files=verified_files,
    )
