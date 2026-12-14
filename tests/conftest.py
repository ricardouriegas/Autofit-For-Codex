"""Setup for every test, set before any test module imports numpy or scikit-learn."""

import os
import tempfile
from pathlib import Path

# Each test process and the hosts it spawns fit small models; with one OpenMP
# thread per process they stop competing for cores. The BLAS and OpenMP pools
# read this once, when first loaded, so it is set here, before the test modules
# under `core/` and `session/` load.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# A real Codex CLI must never run from a test. The worker tests inject a mocked
# app-server; this refusal protects any test that accidentally misses the mock.
_REFUSE = Path(tempfile.mkdtemp(prefix="autofit-tests-bin-"))
(_REFUSE / "codex").write_text(
    '#!/bin/sh\necho "the real codex must not run in tests" >&2\nexit 97\n'
)
(_REFUSE / "codex").chmod(0o755)
os.environ["PATH"] = f"{_REFUSE}:{os.environ['PATH']}"

# Without keys, a test that would reach the TabPFN API or an LLM provider fails
# instead of calling it. Test doubles under tests/ stand in for both.
for _key in (
    "TABPFN_TOKEN",
    "OPENAI_API_KEY",
):
    os.environ.pop(_key, None)
# `autofit doctor` checks a token against the API: here it gets no answer.
os.environ["TABPFN_CLIENT_API_URL"] = "http://127.0.0.1:9"
# Nor the TabPFN tokens `autofit login` saved for this user.
os.environ["AUTOFIT_TOKEN_FILE"] = str(_REFUSE / "no_tabpfn_token")
os.environ["AUTOFIT_LOGIN_TOKEN_FILE"] = str(_REFUSE / "no_login_token")
# `autofit doctor` runs as from a shell unless a test says it is the plugin's.
# Nor the user's own sessions: a test that names no session root gets an empty
# one, never `~/.autofit/sessions`, where a command could reach a running fit.
os.environ["AUTOFIT_SESSION_ROOT"] = str(_REFUSE / "sessions")
# Nor reports in the checkout: a test with no report folder writes its report
# to a temporary directory.
os.environ["AUTOFIT_PROJECT_DIR"] = str(_REFUSE / "project")
(_REFUSE / "project").mkdir()
