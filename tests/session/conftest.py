"""Shared session-test setup."""

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _release_host_locks() -> Iterator[None]:
    """Release simulated live-host locks after each test."""
    yield
    from session_helpers import release_host_locks

    release_host_locks()
