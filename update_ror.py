from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import boto3
import requests
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

ZENODO_URL = "https://zenodo.org/api/records/?communities=ror-data&sort=mostrecent"
ZIP_SUFFIX = "-ror-data.zip"
JSON_SUFFIX = "-ror-data.json"
TIMEOUT = 60

_VERSION_RE = re.compile(r"^v(?P<major>\d+)\.(?P<minor>\d+)-(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})$")
_ROR_VERSION_RE = re.compile(r"^v(?P<major>\d+)\.(?P<minor>\d+)-(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})$")


# NOTE: The following functions are duplicated from s2aff/util/s3.py
# This is intentional - update_ror.py runs independently of s2aff.
# If you modify these functions, also update s2aff/util/s3.py


def _iter_s3_objects(s3, bucket: str, prefix: str) -> Iterable[dict[str, Any]]:
    continuation = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = s3.list_objects_v2(**kwargs)
        yield from response.get("Contents", [])
        if not response.get("IsTruncated"):
            break
        continuation = response.get("NextContinuationToken")


def _parse_ror_version(version: str) -> tuple[int, int, int, int, int] | None:
    match = _ROR_VERSION_RE.match(version)
    if not match:
        return None
    return (
        int(match.group("year")),
        int(match.group("month")),
        int(match.group("day")),
        int(match.group("major")),
        int(match.group("minor")),
    )


def get_ror_version():
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    suffix = "-ror-data.json"
    bucket = "ai2-s2-research-public"
    prefix = "s2aff-release"
    try:
        files = [obj for obj in _iter_s3_objects(s3, bucket=bucket, prefix=prefix) if obj["Key"].endswith(suffix)]
    except (BotoCoreError, ClientError):
        return None

    if not files:
        return None

    parsed = []
    for obj in files:
        filename = obj["Key"].split("/")[-1]
        version = filename[: -len(suffix)]
        parsed_version = _parse_ror_version(version)
        if parsed_version:
            parsed.append((parsed_version, obj))

    if parsed:
        parsed.sort(key=lambda item: (item[0], item[1].get("LastModified")))
        most_recent_file = parsed[-1][1]
    else:
        most_recent_file = max(files, key=lambda x: x.get("LastModified"))

    return most_recent_file["Key"].split("/")[-1].split(suffix)[0]


def _parse_version(version: str):
    match = _VERSION_RE.match(version)
    if not match:
        return None
    return (
        int(match.group("year")),
        int(match.group("month")),
        int(match.group("day")),
        int(match.group("major")),
        int(match.group("minor")),
    )


def _select_zenodo_file(files):
    candidates = []
    for entry in files:
        key = entry.get("key", "")
        if key.endswith(ZIP_SUFFIX):
            version = key[: -len(ZIP_SUFFIX)]
            candidates.append((_parse_version(version), entry))
    if not candidates:
        raise RuntimeError("Zenodo record did not include a *-ror-data.zip file.")
    parsed = [c for c in candidates if c[0] is not None]
    if parsed:
        parsed.sort(key=lambda item: item[0])
        return parsed[-1][1]
    return candidates[0][1]


def _select_json_member(members):
    preferred = [m for m in members if m.endswith(JSON_SUFFIX) and not m.endswith("_schema_v2.json")]
    if preferred:
        if len(preferred) == 1:
            return preferred[0]
        parsed = []
        for name in preferred:
            version = Path(name).name[: -len(JSON_SUFFIX)]
            parsed_version = _parse_version(version)
            if parsed_version:
                parsed.append((parsed_version, name))
        if parsed:
            parsed.sort(key=lambda item: item[0])
            return parsed[-1][1]
        return preferred[0]

    fallback = [m for m in members if m.endswith(".json")]
    if not fallback:
        raise RuntimeError("No JSON files found inside the ROR zip.")
    return fallback[0]


def _get_latest_record():
    response = requests.get(ZENODO_URL, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    hits = payload.get("hits", {}).get("hits", [])
    if not hits:
        raise RuntimeError("Zenodo response did not contain any records.")
    return hits[0]


def _publish_latest():
    """Run the original v0.300 Zenodo and S3 refresh."""
    record = _get_latest_record()
    zenodo_file = _select_zenodo_file(record.get("files", []))
    download_url = zenodo_file["links"]["self"]
    file_name = zenodo_file["key"]
    latest_version = file_name[: -len(ZIP_SUFFIX)]

    current_version = get_ror_version()
    if current_version:
        print("Currently used version is " + current_version)
    else:
        print("Currently used version is UNKNOWN (S3 lookup failed).")
    print("Latest version is " + latest_version)

    if current_version and latest_version == current_version:
        print("ROR up to date. No action required.")
        raise SystemExit(0)

    print("Downloading latest version from Zenodo...")
    download_response = requests.get(download_url, timeout=TIMEOUT)
    download_response.raise_for_status()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        zip_path = tmpdir_path / file_name
        zip_path.write_bytes(download_response.content)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            members = zip_ref.namelist()
            zip_ref.extractall(tmpdir_path)

        json_member = _select_json_member(members)
        src_path = tmpdir_path / json_member
        if not src_path.exists():
            raise RuntimeError(f"Expected JSON file not found after unzip: {json_member}")

        new_filename = f"{latest_version}{JSON_SUFFIX}"
        dst_path = Path.cwd() / new_filename
        if dst_path.exists():
            dst_path.unlink()
        shutil.move(str(src_path), dst_path)

    # upload to S3
    s3 = boto3.client("s3")

    bucket_name = "ai2-s2-research-public"
    folder_name = "s2aff-release"

    upload_key = f"{folder_name}/{new_filename}"
    print(f"Uploading {new_filename} to https://s3-us-west-2.amazonaws.com/ai2-s2-research-public/{upload_key}")

    s3.upload_file(
        new_filename,
        bucket_name,
        upload_key,
        ExtraArgs={
            "ContentType": "application/json",
            "ACL": "public-read",
        },
    )
    print("Upload complete.")


def rebuild_v2(
    dump: Path,
    base: Path,
    checkpoint: Path,
    out: Path,
    *,
    wikidata: Path | None = None,
    company_main: Path | None = None,
    amp: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build a new local release atomically without uploading or retraining."""
    from s2aff.v2 import shared_names
    from s2aff.v2.io import digest
    from s2aff.v2.retriever import Index, Retriever
    from s2aff.v2.ror_rich import build_release

    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Use a new directory for the rebuilt index: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        release = Path(work) / "release"
        counts = build_release(dump, release, wikidata)
        dump_sha = digest(dump)
        guard_meta = shared_names.build_from_dump(release, dump, dump_sha, company_main, amp=amp)
        model, tok = Retriever.load(base, checkpoint)
        index = Index.build(model.to(device), tok, release / "passages.jsonl")
        index.save(release / "index.pt", checkpoint, release / "ror_rich.jsonl")
        manifest = {
            "ror_version": dump.name.removesuffix(JSON_SUFFIX),
            "dump_sha256": dump_sha,
            "wikidata_sha256": digest(wikidata) if wikidata else None,
            "checkpoint_sha256": digest(checkpoint),
            "shared_name_guard": guard_meta,
            "files": {p.name: digest(p) for p in sorted(release.iterdir())},
            **counts,
        }
        (release / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        release.rename(out)
        return manifest


def main(argv: list[str] | None = None) -> None:
    """Preserve the no-argument legacy workflow and isolate the local v2 command."""
    parser = argparse.ArgumentParser(description="Refresh ROR. No arguments publishes the legacy release to S3.")
    sub = parser.add_subparsers(dest="command")
    local = sub.add_parser("v2", help="Rebuild a local SPECTER3 index from a ROR v2 JSON release")
    local.add_argument("--dump", type=Path, required=True)
    local.add_argument("--base", type=Path, required=True, help="Local SPECTER3-base snapshot")
    local.add_argument("--checkpoint", type=Path, required=True)
    local.add_argument("--out", type=Path, required=True, help="New output directory")
    local.add_argument("--wikidata", type=Path, help="Optional Wikidata alias JSONL")
    local.add_argument("--company-main", type=Path, help="Optional company_main.tsv overrides for shared_names.json")
    local.add_argument(
        "--amp",
        action="store_true",
        help="Deprecated no-op (&/+ -> and normalization is always enabled in shared_names)",
    )
    local.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if args.command == "v2":
        manifest = rebuild_v2(
            args.dump,
            args.base,
            args.checkpoint,
            args.out,
            wikidata=args.wikidata,
            company_main=args.company_main,
            amp=args.amp,
            device=args.device,
        )
        print(json.dumps(manifest, indent=2))
    else:
        _publish_latest()


if __name__ == "__main__":
    main()
