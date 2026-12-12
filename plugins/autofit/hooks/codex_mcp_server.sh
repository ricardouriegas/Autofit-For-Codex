#!/bin/sh
# Codex Desktop local MCP entry point.
root="${1:?plugin root}"
data="${2:-${XDG_DATA_HOME:-$HOME/.local/share}/autofit}"
mkdir -p "$data"
export AUTOFIT_HOME="${AUTOFIT_HOME:-$data}"
export UV_CACHE_DIR="$data/uv-cache"
export UV_PROJECT_ENVIRONMENT="$data/venv"
exec uv run --project "$root" --locked --no-dev autofit-mcp
