"""Local Sign in with ChatGPT support for the Codex Autofit worker.

The credential never enters the browser widget, MCP result, or a child
process's command line. It is stored by the operating-system keyring and only
passed to ``codex app-server`` through its ``ACCESS_TOKEN`` environment value.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import secrets
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

AUTH_BASE = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
USAGE_SETTINGS_URL = "https://chatgpt.com/settings/usage"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
SERVICE = "priorlabs.autofit.chatgpt"
ACCOUNT = "default"
_LOCK = threading.RLock()
_PENDING: dict[str, Any] | None = None
_LOGIN_STATUS: dict[str, Any] = {"state": "disconnected"}


class ChatGPTAuthError(RuntimeError):
    """An actionable error from ChatGPT sign-in or plan authorization."""


def _home() -> Path:
    return Path(os.environ.get("AUTOFIT_HOME", Path.home() / ".autofit")).expanduser()


def _keyring() -> Any:
    try:
        import keyring

        backend = keyring.get_keyring()
        if getattr(backend, "priority", 0) <= 0:
            raise ChatGPTAuthError(
                "No secure OS credential store is available. Enable macOS Keychain, "
                "GNOME Keyring, or another supported keyring, then sign in again."
            )
        return keyring
    except ImportError as exc:  # pragma: no cover - packaging error
        raise ChatGPTAuthError(
            "Autofit's secure credential support is missing. Reinstall the plugin."
        ) from exc


def _load() -> dict[str, Any] | None:
    value = _keyring().get_password(SERVICE, ACCOUNT)
    if not value:
        return None
    try:
        obj = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ChatGPTAuthError(
            "The saved ChatGPT connection is damaged; sign in again."
        ) from exc
    return obj if isinstance(obj, dict) else None


def _save(credentials: dict[str, Any]) -> None:
    _keyring().set_password(
        SERVICE, ACCOUNT, json.dumps(credentials, separators=(",", ":"))
    )


def _host_id() -> str:
    path = _home() / "chatgpt_host_id"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        value = path.read_text().strip()
        if value:
            return value
    except FileNotFoundError:
        pass
    value = f"urn:uuid:{uuid.uuid4()}"
    temp = path.with_suffix(".tmp")
    temp.write_text(value + "\n")
    os.chmod(temp, 0o600)
    os.replace(temp, path)
    return value


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _unb64url(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _verify_id_token(token: str, *, client_id: str, nonce: str) -> dict[str, Any]:
    """Verify the ID token signature and the identity claims before saving it."""
    try:
        encoded_header, encoded_claims, encoded_signature = token.split(".")
        header = json.loads(_unb64url(encoded_header))
        claims = json.loads(_unb64url(encoded_claims))
    except (ValueError, json.JSONDecodeError) as exc:
        raise ChatGPTAuthError("ChatGPT returned an invalid ID token.") from exc
    if header.get("alg") != "RS256" or not header.get("kid"):
        raise ChatGPTAuthError("ChatGPT returned an unsupported ID-token signature.")
    try:
        discovery = (
            httpx.get(f"{AUTH_BASE}/.well-known/openid-configuration", timeout=15.0)
            .raise_for_status()
            .json()
        )
        jwks = httpx.get(discovery["jwks_uri"], timeout=15.0).raise_for_status().json()
        jwk = next(k for k in jwks["keys"] if k.get("kid") == header["kid"])
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding, rsa

        public_key = rsa.RSAPublicNumbers(
            int.from_bytes(_unb64url(jwk["e"]), "big"),
            int.from_bytes(_unb64url(jwk["n"]), "big"),
        ).public_key()
        public_key.verify(
            _unb64url(encoded_signature),
            f"{encoded_header}.{encoded_claims}".encode("ascii"),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    except StopIteration as exc:
        raise ChatGPTAuthError(
            "ChatGPT's signing key was not found; retry sign-in."
        ) from exc
    except ChatGPTAuthError:
        raise
    except Exception as exc:
        raise ChatGPTAuthError(
            "Could not verify ChatGPT's ID token; retry sign-in."
        ) from exc

    now = int(time.time())
    audience = claims.get("aud")
    if (
        claims.get("iss") != AUTH_BASE
        or client_id
        not in ([audience] if isinstance(audience, str) else audience or [])
        or claims.get("nonce") != nonce
        or not isinstance(claims.get("exp"), (int, float))
        or claims["exp"] <= now
        or not claims.get("sub")
    ):
        raise ChatGPTAuthError(
            "ChatGPT sign-in could not be verified; start sign-in again."
        )
    return claims


def _exchange_code(
    code: str, client_id: str, verifier: str, redirect_uri: str
) -> dict[str, Any]:
    try:
        response = httpx.post(
            f"{AUTH_BASE}/api/accounts/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "resource": RESOURCE,
            },
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        raise ChatGPTAuthError(
            "Could not reach ChatGPT to finish sign-in; retry."
        ) from exc
    if response.is_error:
        raise ChatGPTAuthError("ChatGPT did not accept this sign-in code; start again.")
    try:
        data = response.json()
    except ValueError as exc:
        raise ChatGPTAuthError("ChatGPT returned an invalid sign-in response.") from exc
    if (
        not isinstance(data, dict)
        or not data.get("id_token")
        or not data.get("access_token")
    ):
        raise ChatGPTAuthError(
            "ChatGPT did not return a verifiable renewable session; sign in again."
        )
    scopes = set(str(data.get("scope") or "").split())
    if "chatgpt.tokens.use.direct" not in scopes:
        raise ChatGPTAuthError(
            "Sign-in succeeded, but ChatGPT plan usage was not authorized. "
            "Reconnect and enable plan usage to run Autofit's agent."
        )
    identity = _verify_id_token(
        data["id_token"], client_id=client_id, nonce=verifier_nonce()
    )
    return {"tokens": data, "scopes": sorted(scopes), "identity": identity}


def verifier_nonce() -> str:
    """The nonce is attached to the active in-memory attempt, never the token."""
    with _LOCK:
        if not _PENDING:
            raise ChatGPTAuthError("The sign-in attempt expired; start again.")
        return str(_PENDING["nonce"])


def _finish_callback(query: dict[str, list[str]], redirect_uri: str) -> str:
    global _PENDING, _LOGIN_STATUS
    with _LOCK:
        pending = _PENDING
    if not pending:
        raise ChatGPTAuthError("This sign-in attempt has expired; start again.")
    if not secrets.compare_digest((query.get("state") or [""])[0], pending["state"]):
        raise ChatGPTAuthError(
            "ChatGPT returned an invalid sign-in state; start again."
        )
    if query.get("error"):
        reason = (
            "ChatGPT plan usage was not authorized."
            if query["error"][0] == "access_denied"
            else "ChatGPT sign-in failed."
        )
        raise ChatGPTAuthError(reason)
    code = (query.get("code") or [""])[0]
    client_id = (query.get("client_id") or [pending["client_id"]])[0]
    if not code or (
        pending["client_id"] != "dynamic_agent_client"
        and client_id != pending["client_id"]
    ):
        raise ChatGPTAuthError(
            "ChatGPT returned an incomplete sign-in response; start again."
        )
    result = _exchange_code(code, client_id, pending["verifier"], redirect_uri)
    identity = result["identity"]
    tokens = result["tokens"]
    expires_in = int(tokens.get("expires_in", 3600))
    credential = {
        "client_id": client_id,
        "host_id": pending["host_id"],
        "issuer": AUTH_BASE,
        "subject": identity["sub"],
        "email": identity.get("email"),
        "name": identity.get("name"),
        "id_token": tokens["id_token"],
        "access_token": tokens["access_token"],
        "refresh_token": tokens.get("refresh_token"),
        "expires_at": int(time.time()) + expires_in,
        "scopes": result["scopes"],
    }
    if not credential["refresh_token"]:
        raise ChatGPTAuthError(
            "ChatGPT did not grant a renewable session; reconnect and allow usage."
        )
    _save(credential)
    with _LOCK:
        _PENDING = None
        _LOGIN_STATUS = {
            "state": "connected",
            "email": credential["email"],
            "sharing": True,
            "expires_at": credential["expires_at"],
            "usage_settings_url": USAGE_SETTINGS_URL,
        }
    return "ChatGPT is connected. Autofit can use the plan allowance you authorized."


class _CallbackHandler(BaseHTTPRequestHandler):
    server: ThreadingHTTPServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/auth/callback":
            self.send_error(404)
            return
        try:
            message = _finish_callback(
                urllib.parse.parse_qs(parsed.query), self.server.redirect_uri
            )  # type: ignore[attr-defined]
            status, heading = 200, "Autofit connected"
        except ChatGPTAuthError as exc:
            global _LOGIN_STATUS, _PENDING
            message = str(exc)
            status, heading = 400, "Sign-in needs attention"
            with _LOCK:
                _LOGIN_STATUS = {"state": "error", "message": message}
                _PENDING = None
        page = (
            "<!doctype html><meta charset=utf-8><title>Autofit</title>"
            "<main style='font:16px system-ui;max-width:36rem;margin:10vh auto'>"
            f"<h1>{html.escape(heading)}</h1><p>{html.escape(message)}</p>"
            "<p>You can close this tab and return to Codex.</p></main>"
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def log_message(self, _format: str, *_args: object) -> None:
        return


def begin_sign_in(*, open_browser: bool = True) -> dict[str, Any]:
    """Start the browser authorization flow and return a safe status snapshot."""
    global _PENDING, _LOGIN_STATUS
    with _LOCK:
        if _PENDING:
            return {
                "state": "waiting_for_browser",
                "authorization_url": _PENDING["url"],
            }
        saved = _load()
        client_id = str(saved["client_id"]) if saved else "dynamic_agent_client"
        state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(48)
        challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
        server = ThreadingHTTPServer(("127.0.0.1", 0), _CallbackHandler)
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/auth/callback"
        server.redirect_uri = redirect_uri  # type: ignore[attr-defined]
        params: dict[str, str] = {
            "client_id": client_id,
            "ext_agent_host_id": _host_id(),
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": SCOPES,
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
        }
        if saved:
            params["id_token_hint"] = str(saved.get("id_token") or "")
            if saved.get("email"):
                params["login_hint"] = str(saved["email"])
        else:
            params["agent_name_hint"] = "Autofit"
        url = f"{AUTH_BASE}/api/accounts/authorize?{urllib.parse.urlencode(params)}"
        _PENDING = {
            "server": server,
            "client_id": client_id,
            "host_id": params["ext_agent_host_id"],
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "url": url,
        }
        _LOGIN_STATUS = {"state": "waiting_for_browser"}

    def serve() -> None:
        try:
            server.timeout = 300
            server.handle_request()
        finally:
            server.server_close()

    threading.Thread(target=serve, name="autofit-chatgpt-oauth", daemon=True).start()
    opened = webbrowser.open(url) if open_browser else False
    with _LOCK:
        _LOGIN_STATUS = {"state": "waiting_for_browser", "browser_opened": bool(opened)}
    return {
        "state": "waiting_for_browser",
        "browser_opened": bool(opened),
        "authorization_url": url,
    }


def status() -> dict[str, Any]:
    """Return a safe summary of the local ChatGPT connection."""
    global _LOGIN_STATUS
    with _LOCK:
        if _PENDING:
            return {
                "state": "waiting_for_browser",
                "browser_opened": _LOGIN_STATUS.get("browser_opened"),
            }
        saved = _load()
        if saved:
            expired = int(saved.get("expires_at", 0)) <= int(time.time())
            _LOGIN_STATUS = {
                "state": "expired" if expired else "connected",
                "email": saved.get("email"),
                "sharing": "chatgpt.tokens.use.direct" in saved.get("scopes", []),
                "expires_at": saved.get("expires_at"),
                "reconnect_required": expired,
                "usage_settings_url": USAGE_SETTINGS_URL,
            }
        elif _LOGIN_STATUS.get("state") != "error":
            _LOGIN_STATUS = {"state": "disconnected"}
        return {"usage_settings_url": USAGE_SETTINGS_URL, **_LOGIN_STATUS}


def credentials(
    *, refresh_before_s: int = 300, force_refresh: bool = False
) -> dict[str, Any]:
    """Return credentials with a fresh access token, refreshing when needed."""
    with _LOCK:
        saved = _load()
        if not saved:
            raise ChatGPTAuthError(
                "Connect ChatGPT first, then retry this Autofit run."
            )
        if "chatgpt.tokens.use.direct" not in saved.get("scopes", []):
            raise ChatGPTAuthError(
                "ChatGPT plan usage is not enabled for this connection."
            )
        if (
            not force_refresh
            and int(saved.get("expires_at", 0)) > time.time() + refresh_before_s
        ):
            return saved
        if not saved.get("refresh_token"):
            raise ChatGPTAuthError(
                "ChatGPT sign-in expired; reconnect and authorize usage again."
            )
        try:
            response = httpx.post(
                f"{AUTH_BASE}/api/accounts/oauth/token",
                data={
                    "grant_type": "refresh_token",
                    "client_id": saved["client_id"],
                    "refresh_token": saved["refresh_token"],
                    "resource": RESOURCE,
                },
                timeout=30.0,
            )
        except httpx.HTTPError as exc:
            raise ChatGPTAuthError(
                "Could not refresh ChatGPT sign-in; retry when online."
            ) from exc
        if response.is_error:
            raise ChatGPTAuthError(
                "ChatGPT sign-in expired or was revoked; reconnect to continue."
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ChatGPTAuthError(
                "ChatGPT returned an invalid refresh response; reconnect."
            ) from exc
        if not isinstance(data, dict) or not data.get("access_token"):
            raise ChatGPTAuthError("ChatGPT could not refresh this session; reconnect.")
        refreshed_scopes = str(data.get("scope") or " ".join(saved["scopes"])).split()
        if "chatgpt.tokens.use.direct" not in refreshed_scopes:
            raise ChatGPTAuthError(
                "ChatGPT refresh no longer authorizes plan usage; "
                "reconnect to continue."
            )
        saved.update(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token", saved["refresh_token"]),
            expires_at=int(time.time()) + int(data.get("expires_in", 3600)),
            scopes=refreshed_scopes,
        )
        _save(saved)
        return saved


def disconnect() -> dict[str, Any]:
    """Revoke the renewable session and remove the local OS-keyring credential."""
    global _LOGIN_STATUS
    with _LOCK:
        saved = _load()
        if not saved:
            _LOGIN_STATUS = {"state": "disconnected"}
            return {"state": "disconnected", "revoked": True}
        try:
            discovery = (
                httpx.get(f"{AUTH_BASE}/.well-known/openid-configuration", timeout=15.0)
                .raise_for_status()
                .json()
            )
            httpx.post(
                discovery["revocation_endpoint"],
                data={
                    "token": saved["refresh_token"],
                    "token_type_hint": "refresh_token",
                    "client_id": saved["client_id"],
                },
                timeout=15.0,
            ).raise_for_status()
            revoked = True
        except Exception:
            revoked = False
        _keyring().delete_password(SERVICE, ACCOUNT)
        _LOGIN_STATUS = {"state": "disconnected", "revoked": revoked}
        return {"state": "disconnected", "revoked": revoked}
