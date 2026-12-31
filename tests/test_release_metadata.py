from __future__ import annotations

import re
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _first_match(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert match is not None, f"missing release version in {path}"
    return match.group(1)


def test_release_version_has_one_consistent_value():
    project_version = _first_match(ROOT / "pyproject.toml", r'^version\s*=\s*"([^"]+)"')
    citation_version = _first_match(ROOT / "CITATION.cff", r"^version:\s*([^\s]+)")
    lock_version = _first_match(
        ROOT / "uv.lock",
        r'^name = "pyccc"\s*\nversion = "([^"]+)"',
    )
    sphinx_config = runpy.run_path(str(ROOT / "docs" / "conf.py"))

    assert project_version == "1.0.0"
    assert citation_version == project_version
    assert lock_version == project_version
    assert sphinx_config["release"] == project_version
