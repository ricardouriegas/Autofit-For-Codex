"""The repository documentation describes the local Codex plugin accurately."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "autofit"


def test__readme__explains_agent_providers_and_tabpfn_usage() -> None:
    readme = (PLUGIN / "README.md").read_text()

    assert "connect_chatgpt" in readme
    assert "TabPFN API is a separate service" in readme
    assert "AUTOFIT_AGENT_PROVIDER=openai_api" in readme
    assert "API key is never used as" in readme
    assert "automatic fallback" in readme
    assert "autofit_dashboard" in readme


def test__readme__describes_local_codex_plugin() -> None:
    readme = (ROOT / "README.md").read_text()

    assert "local use in Codex Desktop" in readme
    assert "local MCP server" in readme


def test__plugin_mcp__forwards_only_the_agent_provider_variables() -> None:
    config = json.loads((PLUGIN / ".mcp.json").read_text())

    assert config["mcpServers"]["autofit"]["env_vars"] == [
        "AUTOFIT_AGENT_PROVIDER",
        "OPENAI_API_KEY",
    ]
