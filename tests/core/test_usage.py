"""Tests for autofit.core.usage: the TabPFN API's token budget."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from tabpfn_client.client import ServiceClient

from autofit.core import usage
from autofit.core.usage import TokensLeft, experiment_tokens, tokens_left


@pytest.fixture(autouse=True)
def _no_client_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    import tabpfn_client.config

    monkeypatch.setattr(usage, "_authorize", lambda: None)
    monkeypatch.setattr(tabpfn_client.config, "get_access_token", lambda: "t")


def _usage(**fields: object) -> dict:
    """`get_api_usage`'s answer: 5M a day, 20M a month."""
    return {
        "daily_usage": 0,
        "daily_limit": 5_000_000,
        "daily_reset_time": "2026-11-28 00:00:00 UTC",
        "monthly_usage": 0,
        "monthly_limit": 20_000_000,
        "monthly_reset_time": "2026-12-01 00:00:00 UTC",
        **fields,
    }


def _answer(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    def call(*args: object, **kwargs: object) -> object:
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(ServiceClient, name, call)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {"daily_usage": 4_000_000},
            TokensLeft(1_000_000, "daily", "2026-11-28 00:00:00 UTC"),
        ),
        (
            {"monthly_usage": 19_500_000},
            TokensLeft(500_000, "monthly", "2026-12-01 00:00:00 UTC"),
        ),
        (
            {"daily_limit": -1, "monthly_usage": 21_000_000},
            TokensLeft(0, "monthly", "2026-12-01 00:00:00 UTC"),
        ),
        (  # the token fields, where the server sends them, come first
            {"daily_tokens_used": 4_500_000, "daily_token_limit": 6_000_000},
            TokensLeft(1_500_000, "daily", "2026-11-28 00:00:00 UTC"),
        ),
    ],
)
def test__tokens_left__daily_and_monthly__the_tighter_one(
    fields: dict, expected: TokensLeft, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "get_api_usage", _usage(**fields))

    assert tokens_left() == expected


def test__tokens_left__no_limit__none_left(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, "get_api_usage", _usage(daily_limit=-1, monthly_limit=-1))

    assert tokens_left() == TokensLeft(None, None, None)


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("[HTTP 500]"),
        {"current_usage": 3},  # an older server
        # No daily limit, and the monthly one unreadable: not "no limit".
        _usage(daily_limit=-1, monthly_usage=None),
    ],
)
def test__tokens_left__no_answer__none(
    answer: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "get_api_usage", answer)

    assert tokens_left() is None


def test__experiment_tokens__a_folds_quote__times_the_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []

    def quote(request: object, access_token: object = None) -> SimpleNamespace:
        asked.append(request)
        return SimpleNamespace(estimated_cost=10_000)

    monkeypatch.setattr(ServiceClient, "estimate_cost", quote)

    assert experiment_tokens(1000, 12, 8, 24) == 240_000
    request = asked[0]
    shape = (request.train_rows, request.test_rows, request.raw_columns)
    assert shape == (875, 125, 12)
    assert request.n_estimators == 4 and str(request.operation.value) == "predict"
    assert str(getattr(request.model_version, "value", request.model_version)) == "v4"


@pytest.mark.parametrize(
    "answer", [RuntimeError("[HTTP 404]"), SimpleNamespace(estimated_cost=None)]
)
def test__experiment_tokens__no_quote__none(
    answer: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "estimate_cost", answer)

    assert experiment_tokens(1000, 12, 8, 8) is None


def test__ask__no_answer_in_time__none(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    monkeypatch.setattr(usage, "_TIMEOUT_S", 0.05)
    release = threading.Event()

    def slow(*args: object, **kwargs: object) -> dict:
        release.wait(5)
        return _usage()

    monkeypatch.setattr(ServiceClient, "get_api_usage", slow)
    try:
        assert tokens_left() is None
    finally:
        release.set()
