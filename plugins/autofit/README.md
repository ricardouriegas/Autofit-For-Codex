# Autofit for Codex

Autofit is a local Codex desktop plugin for tabular prediction experiments. It
keeps the Python fitting, cross-validation, scoring, ensembles, predictions, and
TabPFN API workflow from the original Autofit project. A resumable Codex
app-server worker proposes and evaluates experiments inside each Autofit
session directory.

## Agent authorization and usage

By default, the agent uses the `connect_chatgpt` MCP tool and explicit Sign in
with ChatGPT flow. Autofit requests permission for eligible ChatGPT plan usage;
usage counts against the user's plan allowance or available credits. Autofit
cannot access other ChatGPT conversations.

Alternatively, to use OpenAI API billing, set `AUTOFIT_AGENT_PROVIDER=openai_api`
and `OPENAI_API_KEY` in the environment Codex uses to start the plugin. Restart
Codex after setting them. The plugin explicitly forwards only these two
environment-variable names to its local MCP server; neither value is written to
the repository. This choice is explicit: an API key is never used as an
automatic fallback. The API key is passed only to the local Codex app-server
through its environment, not a command argument or tool result. API usage is
billed separately by OpenAI. To switch back, set
`AUTOFIT_AGENT_PROVIDER=chatgpt_plan` and use `connect_chatgpt`.

The TabPFN API is a separate service and may incur its own charges. Check
`AUTOFIT_AGENT_PROVIDER` and the selected credential in `check_setup` before
starting a run.

ChatGPT credentials are stored in the operating system credential store.
Disconnect with `disconnect_chatgpt`; check that connection with
`chatgpt_connection_status`. The OpenAI API key remains in the environment you
configure for Codex and is not copied into Autofit's credential store.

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
