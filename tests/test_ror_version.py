import botocore
import botocore.exceptions
import pytest

from s2aff.consts import resolve_ror_version
import s2aff.util.s3 as s3_util
from s2aff.util.s3 import is_standard_ror_version, ror_version_from_path


def _fail_discover():
    raise AssertionError("S3 must not be listed when S2AFF_ROR_VERSION is set")


def test_env_version_wins_without_listing_s3():
    assert resolve_ror_version(" v2.15-2026-10-20 ", discover=_fail_discover) == "v2.15-2026-10-20"


@pytest.mark.parametrize("env_value", [None, "", "  "])
def test_latest_version_is_discovered_when_env_unset(env_value):
    assert resolve_ror_version(env_value, discover=lambda: "v2.16-2026-12-01") == "v2.16-2026-12-01"


def test_failed_discovery_raises_instead_of_falling_back():
    with pytest.raises(RuntimeError, match="S2AFF_ROR_VERSION"):
        resolve_ror_version(None, discover=lambda: None)


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/x/data/v2.15-2026-10-20-ror-data.json", "v2.15-2026-10-20"),
        (
            "https://s3-us-west-2.amazonaws.com/ai2-s2-research-public/s2aff-release/v1.73-2025-10-28-ror-data.json",
            "v1.73-2025-10-28",
        ),
        ("/x/data/custom-ror-data.json", "custom"),
        ("/x/data/v2.15-2026-10-20-patched-ror-data.json", "v2.15-2026-10-20-patched"),
        ("/x/data/ror.json", "ror"),
        ("/x/data/ror_dump", "ror_dump"),
    ],
)
def test_ror_version_from_path(path, expected):
    assert ror_version_from_path(path) == expected


@pytest.mark.parametrize(
    "version,expected",
    [("v2.15-2026-10-20", True), ("custom", False), ("v2.15-2026-10-20-patched", False), (None, False)],
)
def test_is_standard_ror_version(version, expected):
    assert is_standard_ror_version(version) is expected


def _raise(exc):
    def f(*args, **kwargs):
        raise exc

    return f


@pytest.mark.parametrize(
    "exc",
    [
        botocore.exceptions.ProfileNotFound(profile="missing"),
        botocore.exceptions.ConnectTimeoutError(endpoint_url="https://s3.amazonaws.com"),
    ],
)
def test_s3_errors_surface_as_friendly_runtime_error(monkeypatch, exc):
    monkeypatch.setattr(s3_util.boto3, "client", _raise(exc))
    with pytest.raises(RuntimeError, match="S2AFF_ROR_VERSION"):
        resolve_ror_version(None, discover=s3_util.get_ror_version)


def test_s3_listing_uses_short_timeouts(monkeypatch):
    seen = {}

    def fake_client(service, config=None, **kwargs):
        seen["config"] = config
        raise botocore.exceptions.ConnectTimeoutError(endpoint_url="https://s3.amazonaws.com")

    monkeypatch.setattr(s3_util.boto3, "client", fake_client)
    assert s3_util.get_ror_version() is None
    config = seen["config"]
    assert config.signature_version is botocore.UNSIGNED
    assert config.connect_timeout <= 10
    assert config.read_timeout <= 10
    assert config.retries == {"max_attempts": 2}
