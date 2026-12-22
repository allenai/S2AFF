"""Release metadata shared by the Python package, native wheel and Timo."""

import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def test_rust_is_optional_and_timo_requests_matching_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    native = tomllib.loads((ROOT / "s2aff_rust/pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert all(Requirement(dep).name.replace("-", "_") != "s2aff_rust" for dep in project["dependencies"])
    assert native["version"] == project["version"]
    assert project["optional-dependencies"]["rust"] == [f"s2aff_rust=={native['version']}"]
    config = yaml.safe_load((ROOT / "s2aff/timo/config.yaml").read_text(encoding="utf-8"))
    assert "rust" in config["model_variants"]["s2aff_lightgbm"]["extras_require"]
