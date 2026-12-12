# Autofit for Codex

Autofit is a local Codex desktop plugin for tabular prediction experiments. It
keeps the Python fitting, cross-validation, scoring, ensembles, predictions, and
TabPFN API workflow from the original Autofit project. A resumable Codex
app-server worker proposes and evaluates experiments inside each Autofit
session directory.

## ChatGPT connection and usage

Use the `connect_chatgpt` MCP tool to open the explicit Sign in with ChatGPT
flow. Autofit requests permission for eligible ChatGPT plan usage; usage counts
against the user's plan allowance or available credits. Autofit cannot access
other ChatGPT conversations. The TabPFN API is a separate service and may incur
charges. No API key fallback is used for the agent.

Credentials are stored in the operating system credential store. Disconnect
with `disconnect_chatgpt`; check the current state with
`chatgpt_connection_status`. If authorization expires or is revoked, reconnect
and resume the saved session.

## Run workflow

1. Set up the TabPFN account separately and provide its token to Autofit.
2. Connect ChatGPT with `connect_chatgpt`.
3. Call `check_setup`, agree on the target, metric, validation plan, data
   leakage risks, and experiment budget with the user.
4. Start a CSV run with `start_session`. Every generated experiment waits for
   approval by default; approve, edit, or skip it with the session tools.
5. Open `autofit_dashboard` in the conversation to review progress, scores,
   pending experiment diffs, and pause/resume/stop controls.
6. Leave the session running if desired. Later use `list_sessions`,
   `session_status`, and `session_results` to resume work and retrieve the
   fitted model and report.

Runs are bounded by the experiment budget and worker turn budget. The worker
uses workspace-write access limited to its session directory. It requires
network access for TabPFN API calls. Hosted MCP and tool-search features are
not used by this app-server provider.

## Local installation

This is a Codex desktop local plugin for development and personal use. Add this
folder through Codex's local plugin/marketplace flow, or connect its MCP server
from `.mcp.json`. The plugin starts `hooks/codex_mcp_server.sh`, which builds an
isolated runtime under plugin data with `uv`.

The TabPFN API may be billed separately. Review your ChatGPT usage in ChatGPT's
usage settings. See [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source)
and [Codex app-server](https://developers.openai.com/siwc/token-sharing-open-source/codex-app-server).
