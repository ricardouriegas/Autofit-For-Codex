# Autofit for Codex

This repository adapts [Prior Labs Autofit](https://github.com/PriorLabs/autofit)
for local use in Codex Desktop. It keeps Autofit's Python data-science and
TabPFN workflow, replaces Claude Code with a resumable Codex app-server worker,
and adds explicit Sign in with ChatGPT authorization for eligible plan usage.

The Codex plugin lives in [`plugins/autofit`](plugins/autofit/README.md). It
includes a local MCP server, an Autofit skill, an interactive MCP Apps dashboard,
and a repo-scoped local marketplace catalog under `.agents/plugins/`.

## Billing and data

ChatGPT plan usage and the TabPFN API are separate. Autofit asks the user to
authorize plan usage, uses no OpenAI API key fallback, and cannot access other
ChatGPT conversations. TabPFN API calls may incur separate charges. The worker
runs locally, saves its thread in the Autofit session directory, and asks for
approval before each generated experiment by default.

See the plugin README for setup, run controls, reconnecting, and retrieving the
fitted model and report.
