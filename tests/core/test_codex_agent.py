from __future__ import annotations

import inspect
import json
import queue
from pathlib import Path

import pytest

from autofit import hooks
from autofit.chatgpt_auth import ChatGPTAuthError
from autofit.core import codex_agent


def test_effort_is_bounded_to_supported_codex_values() -> None:
    assert codex_agent.effort_level("HIGH") == "high"
    with pytest.raises(ValueError, match="unknown Codex reasoning effort"):
        codex_agent.effort_level("max")


def test_app_server_does_not_inherit_openai_api_key_billing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.test")
    env = codex_agent._app_server_env("chatgpt_plan", "chatgpt-access-token")
    assert env["ACCESS_TOKEN"] == "chatgpt-access-token"
    assert "OPENAI_API_KEY" not in env
    assert "OPENAI_BASE_URL" not in env


def test_api_key_is_forwarded_only_to_the_selected_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "api-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://attacker.example")
    env = codex_agent._app_server_env("openai_api", "api-key")
    assert env["AUTOFIT_OPENAI_API_KEY"] == "api-key"
    assert "OPENAI_API_KEY" not in env
    assert "ACCESS_TOKEN" not in env
    assert "OPENAI_BASE_URL" not in env


def test_api_key_uses_openai_responses_provider() -> None:
    provider_id, config = codex_agent._provider_config("openai_api")
    assert provider_id == "autofit_openai_api"
    assert 'model_provider="autofit_openai_api"' in config
    assert (
        'model_providers.autofit_openai_api.env_key="AUTOFIT_OPENAI_API_KEY"'
        in config
    )


def test_request_preserves_notifications_for_following_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app.cwd = tmp_path
    app.provider = "chatgpt_plan"
    app.model = None
    app.effort = "medium"
    app._id = 0
    app._deferred = []
    app.messages = queue.Queue()
    app.messages.put(
        {"jsonrpc": "2.0", "method": "thread/started", "params": {"threadId": "thread"}}
    )
    app.messages.put(
        {"jsonrpc": "2.0", "id": 1, "result": {"thread": {"id": "thread"}}}
    )
    sent = []
    monkeypatch.setattr(app, "_send", sent.append)

    result = app.request("thread/start", {"cwd": str(tmp_path)})

    assert result["thread"]["id"] == "thread"
    assert app._deferred[0]["method"] == "thread/started"
    assert sent[0]["method"] == "thread/start"


def test_resume_uses_saved_app_server_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app.cwd = tmp_path
    app.provider = "chatgpt_plan"
    app.provider_id = "openai_chatgpt_plan"
    app.model = None
    app.effort = "medium"
    calls = []
    app.request = lambda method, params: (
        calls.append((method, params)) or {"thread": {"id": params["threadId"]}}
    )
    thread = app.start_thread(thread_id="saved-thread", system="rules")
    assert thread == "saved-thread"
    assert calls[0][0] == "thread/resume"
    assert calls[0][1]["threadId"] == "saved-thread"
    assert calls[0][1]["modelProvider"] == "openai_chatgpt_plan"
    assert calls[0][1]["sandbox"] == "workspace-write"


def test_resume_selects_openai_api_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app.cwd = tmp_path
    app.provider = "openai_api"
    app.provider_id = "autofit_openai_api"
    app.model = None
    app.effort = "medium"
    calls = []
    app.request = lambda method, params: (
        calls.append((method, params)) or {"thread": {"id": "thread"}}
    )

    assert app.start_thread(thread_id=None, system="rules") == "thread"
    assert calls[0][1]["modelProvider"] == "autofit_openai_api"


def test_turn_streams_completion_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks.reset()
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app.cwd = tmp_path
    app.effort = "medium"
    app.model = None
    app._deferred = []
    app.messages = queue.Queue()
    app.messages.put(
        {"method": "item/agentMessage/delta", "params": {"delta": "A good idea"}}
    )
    app.messages.put(
        {"method": "turn/completed", "params": {"turn": {"status": "completed"}}}
    )
    app.request = lambda method, params: {"turn": {"id": "turn-1"}}

    text, result = app.run_turn("thread-1", "try one", max_seconds=3)
    assert text == "A good idea"
    assert result["status"] == "completed"


def test_usage_limit_stops_without_api_key_fallback(tmp_path: Path) -> None:
    hooks.reset()
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app.cwd = tmp_path
    app.effort = "medium"
    app.model = None
    app._deferred = []
    app.messages = queue.Queue()
    app.messages.put(
        {
            "method": "turn/completed",
            "params": {
                "turn": {"status": "failed", "error": "429 usage limit reached"}
            },
        }
    )
    app.request = lambda method, params: {"turn": {"id": "turn-1"}}
    with pytest.raises(ChatGPTAuthError, match="usage limit"):
        app.run_turn("thread-1", "try one", max_seconds=3)


def test_app_server_auth_error_is_a_reconnectable_plan_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app._id = 0
    app._deferred = []
    app.messages = queue.Queue()
    app.messages.put(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": -32603, "message": "401 unauthorized"},
        }
    )
    monkeypatch.setattr(app, "_send", lambda payload: None)
    with pytest.raises(ChatGPTAuthError, match="usage limit"):
        app.request("thread/start", {})


def test_app_server_disconnect_is_reported() -> None:
    app = codex_agent._AppServer.__new__(codex_agent._AppServer)
    app._id = 0
    app._deferred = []
    app.messages = queue.Queue()
    app.messages.put(None)
    app._send = lambda payload: None
    with pytest.raises(RuntimeError, match="closed its connection"):
        app.request("thread/start", {})


def test_rotated_token_restarts_server_and_resumes_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "program.md").write_text("Autofit session instructions")
    tokens = iter(("old-token", "new-token"))
    monkeypatch.setattr(
        codex_agent.agent_auth,
        "credentials",
        lambda: {"provider": "chatgpt_plan", "credential": next(tokens)},
    )
    monkeypatch.setattr(codex_agent, "_remaining_experiments", lambda path: 0)
    created = []

    class FakeAppServer:
        def __init__(
            self,
            cwd: Path,
            provider: str,
            credential: str,
            *,
            model: str | None,
            effort: str,
        ) -> None:
            self.credential = credential
            self.resumed = []
            self.steers = []
            created.append(self)

        def start_thread(self, *, thread_id: str | None, system: str) -> str:
            self.resumed.append(thread_id)
            return thread_id or "saved-thread"

        def run_turn(
            self, thread_id: str, prompt: str, *, max_seconds: int
        ) -> tuple[str, dict[str, str]]:
            return "done", {"status": "completed"}

        def close(self) -> None:
            return None

    monkeypatch.setattr(codex_agent, "_AppServer", FakeAppServer)
    hooks.reset()
    codex_agent.run_agent_loop(str(tmp_path), max_iterations=1)
    assert [server.credential for server in created] == ["old-token", "new-token"]
    assert created[1].resumed == ["saved-thread"]


def test_api_key_run_does_not_attempt_chatgpt_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "program.md").write_text("Autofit session instructions")
    monkeypatch.setattr(
        codex_agent.agent_auth,
        "credentials",
        lambda: {
            "provider": "openai_api",
            "credential": "api-key",
        },
    )
    monkeypatch.setattr(codex_agent, "_remaining_experiments", lambda path: 0)
    created = []

    class FakeAppServer:
        def __init__(
            self,
            cwd: Path,
            provider: str,
            credential: str,
            *,
            model: str | None,
            effort: str,
        ) -> None:
            self.provider = provider
            self.credential = credential
            self.steers = []
            created.append(self)

        def start_thread(self, *, thread_id: str | None, system: str) -> str:
            return thread_id or "api-thread"

        def run_turn(
            self, thread_id: str, prompt: str, *, max_seconds: int
        ) -> tuple[str, dict[str, str]]:
            return "done", {"status": "completed"}

        def close(self) -> None:
            return None

    monkeypatch.setattr(codex_agent, "_AppServer", FakeAppServer)
    hooks.reset()
    codex_agent.run_agent_loop(str(tmp_path), max_iterations=1)
    assert len(created) == 1
    assert created[0].provider == "openai_api"
    assert created[0].credential == "api-key"


def test_app_server_crash_restarts_and_resumes_saved_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "program.md").write_text("Autofit session instructions")
    monkeypatch.setattr(
        codex_agent.agent_auth,
        "credentials",
        lambda: {"provider": "chatgpt_plan", "credential": "token"},
    )
    monkeypatch.setattr(codex_agent, "_remaining_experiments", lambda path: 0)
    created = []

    class FakeAppServer:
        def __init__(
            self,
            cwd: Path,
            provider: str,
            credential: str,
            *,
            model: str | None,
            effort: str,
        ) -> None:
            self.steers = []
            self.resumed = []
            self.fail = not created
            created.append(self)

        def start_thread(self, *, thread_id: str | None, system: str) -> str:
            self.resumed.append(thread_id)
            return thread_id or "saved-thread"

        def run_turn(
            self, thread_id: str, prompt: str, *, max_seconds: int
        ) -> tuple[str, dict[str, str]]:
            if self.fail:
                raise RuntimeError("Codex app-server exited while Autofit was running")
            return "resumed", {"status": "completed"}

        def close(self) -> None:
            return None

    monkeypatch.setattr(codex_agent, "_AppServer", FakeAppServer)
    hooks.reset()
    assert codex_agent.run_agent_loop(str(tmp_path), max_iterations=1) == "resumed"
    assert len(created) == 2
    assert created[1].resumed == ["saved-thread"]


def test_session_thread_id_file_is_resumable(tmp_path: Path) -> None:
    path = tmp_path / codex_agent._THREAD_FILE
    path.write_text(json.dumps({"thread_id": "thread-123"}))
    assert codex_agent._read_thread(path) == "thread-123"


def test_dashboard_is_an_apps_bound_tool() -> None:
    from autofit.session import mcp_server

    assert mcp_server.apps.resources()[0].resource.uri == "ui://autofit/dashboard.html"
    assert "Approve" in mcp_server.apps.resources()[0].resource.text
    assert "tools/call" in mcp_server.apps.resources()[0].resource.text
    assert "ui/initialize" in mcp_server.apps.resources()[0].resource.text
    assert mcp_server.server._extensions == [mcp_server.apps]
    assert (
        inspect.signature(mcp_server.start_session).parameters["approval"].default
        is True
    )
    for name in (
        "connect_chatgpt",
        "chatgpt_connection_status",
        "disconnect_chatgpt",
        "session_status",
    ):
        assert mcp_server.server._tool_manager.get_tool(name) is not None
    assert (
        inspect.signature(mcp_server.start_session).parameters["approval"].default
        is True
    )
