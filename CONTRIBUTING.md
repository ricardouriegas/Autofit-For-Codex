# contributing

Bug reports, ideas, and pull requests are welcome. For larger changes, open an
issue first to agree on the approach. Do not include credentials, API tokens, or
private data in an issue.

## development

The Codex desktop plugin and Python package are in `plugins/autofit`. The local
plugin manifest is `.codex-plugin/plugin.json`; its MCP server configuration is
`.mcp.json`. Tests and CI live at the repository root.

Run the Python project from the repository root:

```bash
uv run --project plugins/autofit ruff check .
uv run --project plugins/autofit pytest tests
```

The tests mock the Codex app-server, ChatGPT sign-in, and TabPFN API. A real
sign-in or worker smoke test can use plan allowance and should be run separately.

## releases

When releasing, bump the version in `plugins/autofit/pyproject.toml`,
`.codex-plugin/plugin.json`, and `plugins/autofit/uv.lock` together. The package
and manifest versions must match. The plugin is local to Codex desktop in this
phase and is not published to a public plugin directory.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
