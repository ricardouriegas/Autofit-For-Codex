"""The live page: a snapshot of a running session as one HTML file."""

import json
from pathlib import Path

from autofit.session.live import render_live
from autofit.session.progress import build_progress


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    session = work / "experiments_x"
    session.mkdir(parents=True)
    (session / "_budget.json").write_text(
        json.dumps(
            {"metric": "roc_auc", "greater_is_better": True, "max_iterations": 6}
        )
    )
    rows = [
        ("001_baseline", 0.80, "Baseline", None),
        ("002_ratio", 0.82, "Adds a <ratio>", {"001_baseline": 1, "002_ratio": 3}),
        ("003_bins", None, "Bins age", None),
    ]
    with (session / "experiments.jsonl").open("w") as f:
        for name, score, description, weights in rows:
            d = session / name
            d.mkdir()
            record = {
                "name": name,
                "status": "success" if score is not None else "error",
                "metrics": {"score": score} if score is not None else {"error": "boom"},
                "description": description,
                "dir": str(d),
            }
            if weights:
                record["ensemble"] = {"score": 0.84, "weights": weights}
                record["metrics"]["score_ensemble"] = 0.84
            f.write(json.dumps(record) + "\n")
    return work


def test__render_live__fitting__refreshes_and_shows_what_runs(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    page = render_live(
        progress,
        state="fitting",
        running=[{"experiment": "004_logs", "description": "Logs of charges", "ts": 1}],
        pending=[],
        paused=False,
        chatgpt_account="user@example.com",
        labels={"data": "churn.csv"},
    )

    assert '<meta http-equiv="refresh" content="5">' in page
    assert "Uses your eligible ChatGPT plan allowance or credits" in page
    assert "View ChatGPT usage" in page
    assert "$0.00" not in page
    assert "<script" not in page and "Adds a &lt;ratio&gt;" in page
    assert "004_logs" in page and "Logs of charges" in page
    assert "2.5% better" in page and "new best when it ran" in page
    assert "in the ensemble" in page and "75%" in page
    assert page.index("Bins age") < page.index("Adds a &lt;ratio&gt;")  # newest first


def test__render_live__waiting__the_decision_and_its_commands(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    page = render_live(
        progress,
        state="fitting",
        running=[],
        pending=[{"experiment": "004_logs", "description": "Logs of charges"}],
        paused=False,
        chatgpt_account=None,
    )

    assert "Waits for your decision" in page and "autofit approve -s ab12cd" in page
    assert "Approve or skip in the Autofit dashboard" in page
    assert "waiting for you" in page


def test__render_live__chatgpt_plan_usage_is_not_misreported_as_dollars(
    tmp_path: Path,
) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    def page(state: str) -> str:
        return render_live(
            progress,
            state=state,
            running=[],
            pending=[],
            paused=False,
            chatgpt_account="user@example.com",
        )

    running, done = page("fitting"), page("fitted")

    assert "eligible ChatGPT plan allowance or credits" in running + done
    assert "View ChatGPT usage" in running + done
    assert "$0.00" not in running + done


def test__render_live__done__no_refresh_and_links_the_report(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="done")

    page = render_live(
        progress,
        state="fitted",
        running=[],
        pending=[],
        paused=False,
        chatgpt_account=None,
        report="/somewhere/autofit-report-ab12cd.html",
    )

    assert "refresh" not in page.split("</head>")[0]
    assert 'href="autofit-report-ab12cd.html"' in page
