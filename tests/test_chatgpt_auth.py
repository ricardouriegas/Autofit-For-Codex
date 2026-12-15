from __future__ import annotations

import json
import time
from typing import Any

import pytest

from autofit import chatgpt_auth as auth


def test_status_without_saved_connection_is_disconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth, "_load", lambda: None)
    monkeypatch.setattr(auth, "_LOGIN_STATUS", {"state": "disconnected"})

    assert auth.status()["state"] == "disconnected"


def test_dynamic_registration_finishes_with_issued_client_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = {}
    auth._PENDING = {
        "client_id": "dynamic_agent_client",
        "state": "state-1",
        "nonce": "nonce-1",
        "verifier": "pkce-verifier",
        "host_id": "urn:uuid:test",
    }
    monkeypatch.setattr(
        auth,
        "_exchange_code",
        lambda *args: {
            "tokens": {
                "id_token": "signed-id-token",
                "access_token": "access",
                "refresh_token": "refresh",
                "expires_in": 3600,
            },
            "scopes": ["chatgpt.tokens.use.direct"],
            "identity": {"sub": "subject", "email": "user@example.test"},
        },
    )
    monkeypatch.setattr(
        auth,
        "_verify_id_token",
        lambda token, **kwargs: {"sub": "subject", "email": "user@example.test"},
    )
    monkeypatch.setattr(auth, "_save", lambda credential: saved.update(credential))

    message = auth._finish_callback(
        {"state": ["state-1"], "code": ["code"], "client_id": ["issued-client"]},
        "http://127.0.0.1:43210/auth/callback",
    )

    assert "connected" in message
    assert saved["client_id"] == "issued-client"
    assert saved["host_id"] == "urn:uuid:test"
    assert saved["refresh_token"] == "refresh"
    assert auth._PENDING is None


def test_declined_plan_permission_is_actionable() -> None:
    auth._PENDING = {"state": "s", "client_id": "client"}
    with pytest.raises(auth.ChatGPTAuthError, match="plan usage was not authorized"):
        auth._finish_callback(
            {"state": ["s"], "error": ["access_denied"]}, "http://localhost/callback"
        )
    auth._PENDING = None


def test_callback_rejects_invalid_state() -> None:
    auth._PENDING = {"state": "expected", "client_id": "client"}
    with pytest.raises(auth.ChatGPTAuthError, match="invalid sign-in state"):
        auth._finish_callback(
            {"state": ["wrong"], "code": ["code"]}, "http://localhost/callback"
        )
    auth._PENDING = None


def test_plan_scope_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        is_error = False

        def json(self) -> dict[str, str]:
            return {"id_token": "id-token", "scope": "openid", "access_token": "access"}

    monkeypatch.setattr(auth.httpx, "post", lambda *a, **k: Response())
    monkeypatch.setattr(
        auth,
        "_verify_id_token",
        lambda *a, **k: pytest.fail("must not verify without plan scope"),
    )
    with pytest.raises(auth.ChatGPTAuthError, match="plan usage was not authorized"):
        auth._exchange_code("code", "client", "verifier", "http://127.0.0.1/callback")


class MemoryKeyring:
    priority = 1

    def __init__(self, saved: dict[str, Any] | None) -> None:
        self.saved = saved

    def get_password(self, service: str, account: str) -> str | None:
        return json.dumps(self.saved) if self.saved else None

    def set_password(self, service: str, account: str, value: str) -> None:
        self.saved = json.loads(value)

    def delete_password(self, service: str, account: str) -> None:
        self.saved = None


def test_expired_credentials_refresh_and_rotate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryKeyring(
        {
            "client_id": "client",
            "access_token": "old",
            "refresh_token": "refresh",
            "expires_at": int(time.time()) - 10,
            "scopes": ["chatgpt.tokens.use.direct"],
        }
    )
    monkeypatch.setattr(auth, "_keyring", lambda: store)

    class Response:
        is_error = False

        def json(self) -> dict[str, Any]:
            return {
                "access_token": "new",
                "refresh_token": "rotated",
                "expires_in": 3600,
            }

    monkeypatch.setattr(auth.httpx, "post", lambda *a, **k: Response())
    fresh = auth.credentials()
    assert fresh["access_token"] == "new"
    assert fresh["refresh_token"] == "rotated"
    assert fresh["expires_at"] > time.time()


def test_force_refresh_replaces_a_server_rejected_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryKeyring(
        {
            "client_id": "client",
            "access_token": "rejected",
            "refresh_token": "refresh",
            "expires_at": int(time.time()) + 3600,
            "scopes": ["chatgpt.tokens.use.direct"],
        }
    )
    monkeypatch.setattr(auth, "_keyring", lambda: store)

    class Response:
        is_error = False

        def json(self) -> dict[str, str | int]:
            return {"access_token": "fresh", "expires_in": 3600}

    monkeypatch.setattr(auth.httpx, "post", lambda *a, **k: Response())
    assert auth.credentials(force_refresh=True)["access_token"] == "fresh"


def test_revoked_refresh_requires_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryKeyring(
        {
            "client_id": "client",
            "access_token": "old",
            "refresh_token": "revoked",
            "expires_at": 0,
            "scopes": ["chatgpt.tokens.use.direct"],
        }
    )
    monkeypatch.setattr(auth, "_keyring", lambda: store)

    class Response:
        is_error = True

    monkeypatch.setattr(auth.httpx, "post", lambda *a, **k: Response())
    with pytest.raises(auth.ChatGPTAuthError, match="expired or was revoked"):
        auth.credentials()


def test_status_reports_expired_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryKeyring(
        {
            "email": "user@example.test",
            "expires_at": int(time.time()) - 1,
            "scopes": ["chatgpt.tokens.use.direct"],
        }
    )
    monkeypatch.setattr(auth, "_keyring", lambda: store)
    auth._PENDING = None
    assert auth.status()["state"] == "expired"
