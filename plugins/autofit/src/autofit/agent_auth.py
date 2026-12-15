"""Select credentials for Autofit's experiment agent."""

from __future__ import annotations

import os
from typing import Any

CHATGPT_PROVIDER = "chatgpt_plan"
OPENAI_API_PROVIDER = "openai_api"
PROVIDER_ENV = "AUTOFIT_AGENT_PROVIDER"


def provider() -> str:
    """Return the explicitly selected agent provider, defaulting to ChatGPT."""
    value = os.environ.get(PROVIDER_ENV, CHATGPT_PROVIDER).strip().lower()
    if value not in (CHATGPT_PROVIDER, OPENAI_API_PROVIDER):
        raise RuntimeError(
            f"unknown {PROVIDER_ENV} {value!r}: use {CHATGPT_PROVIDER} or "
            f"{OPENAI_API_PROVIDER}"
        )
    return value


def credentials() -> dict[str, str]:
    """Return the selected provider credential without exposing it in results."""
    selected = provider()
    if selected == OPENAI_API_PROVIDER:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                f"{PROVIDER_ENV}={OPENAI_API_PROVIDER} requires OPENAI_API_KEY "
                "in the environment where Codex starts the Autofit plugin."
            )
        return {"provider": selected, "credential": key}

    from autofit.chatgpt_auth import credentials as chatgpt_credentials

    return {
        "provider": selected,
        "credential": chatgpt_credentials()["access_token"],
    }


def status() -> dict[str, Any]:
    """Return safe setup details for the explicitly selected provider."""
    selected = provider()
    if selected == OPENAI_API_PROVIDER:
        configured = bool(os.environ.get("OPENAI_API_KEY", "").strip())
        return {
            "provider": selected,
            "state": "configured" if configured else "disconnected",
            "connected": configured,
            "billing": "openai_api",
            "detail": "OpenAI API key configured (not validated)"
            if configured
            else "OpenAI API key not found in the Codex environment",
            "fix": None
            if configured
            else f"Set {PROVIDER_ENV}={OPENAI_API_PROVIDER} and OPENAI_API_KEY "
            "before starting Codex.",
        }

    from autofit.chatgpt_auth import status as chatgpt_status

    auth = chatgpt_status()
    connected = auth.get("state") == "connected" and bool(auth.get("sharing"))
    return {
        **auth,
        "provider": selected,
        "connected": connected,
        "billing": "chatgpt_plan",
        "detail": f"ChatGPT plan usage connected ({auth.get('email') or 'account'})"
        if connected
        else "ChatGPT plan usage is not connected",
        "fix": None
        if connected
        else (
            "Use connect_chatgpt and explicitly authorize eligible ChatGPT "
            "plan usage."
        ),
    }
