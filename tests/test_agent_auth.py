from __future__ import annotations

import pytest

from autofit import agent_auth


def test_chatgpt_plan_remains_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(agent_auth.PROVIDER_ENV, raising=False)
    assert agent_auth.provider() == agent_auth.CHATGPT_PROVIDER


def test_api_key_provider_requires_explicit_selection_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(agent_auth.PROVIDER_ENV, agent_auth.OPENAI_API_PROVIDER)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="requires OPENAI_API_KEY"):
        agent_auth.credentials()

    monkeypatch.setenv("OPENAI_API_KEY", "not-returned-in-status")
    assert agent_auth.credentials() == {
        "provider": agent_auth.OPENAI_API_PROVIDER,
        "credential": "not-returned-in-status",
    }

    status = agent_auth.status()
    assert status["connected"] is True
    assert status["provider"] == agent_auth.OPENAI_API_PROVIDER
    assert "not-returned-in-status" not in repr(status)


def test_unknown_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(agent_auth.PROVIDER_ENV, "other")
    with pytest.raises(RuntimeError, match="unknown AUTOFIT_AGENT_PROVIDER"):
        agent_auth.provider()
