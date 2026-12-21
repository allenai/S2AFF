"""The Rust extension must match the index format s2aff expects."""

from types import SimpleNamespace

import pytest

from s2aff import rust_backend


@pytest.mark.parametrize("module", [SimpleNamespace(CACHE_VERSION=9), SimpleNamespace()])
def test_stale_extension_is_refused(monkeypatch, module):
    monkeypatch.setattr(rust_backend, "s2aff_rust", module)
    with pytest.raises(RuntimeError, match="index format"):
        rust_backend.check_rust_module_version()


def test_matching_extension_passes(monkeypatch):
    module = SimpleNamespace(CACHE_VERSION=rust_backend.RUST_INDEX_CACHE_VERSION)
    monkeypatch.setattr(rust_backend, "s2aff_rust", module)
    rust_backend.check_rust_module_version()


def test_installed_extension_matches():
    if not rust_backend._rust_module_available():
        pytest.skip("rust backend not installed")
    rust_backend.check_rust_module_version()
