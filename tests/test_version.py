"""The local Codex plugin, package, and lock agree on Autofit's version."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "autofit"


def test__version__same_in_plugin_pyproject_and_lock() -> None:
    plugin = json.loads((PLUGIN / ".codex-plugin" / "plugin.json").read_text())
    pyproject = tomllib.loads((PLUGIN / "pyproject.toml").read_text())
    lock = tomllib.loads((PLUGIN / "uv.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "autofit"]

    assert locked == [pyproject["project"]["version"]], "run `uv lock`"
    assert plugin["version"] == pyproject["project"]["version"]
