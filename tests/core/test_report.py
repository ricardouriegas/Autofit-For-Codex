"""The session report: its facts, the checked text and the HTML page."""

import json
from pathlib import Path

import numpy as np

from autofit.core.report import save_report
from autofit.core.report_facts import build_facts
from autofit.core.report_html import render_html, scores_chart
from autofit.core.report_template import template_text
from autofit.records import change_text

TEMPLATE = "from sklearn.pipeline import Pipeline\nmodel = make_model()\n"


def _session(tmp_path: Path, records: list[dict], **budget: object) -> Path:
    work = tmp_path / "work"
    session = work / "experiments_x"
    session.mkdir(parents=True)
    (work / "train.py").write_text(TEMPLATE)
    for r in records:
        d = session / r["name"]
        d.mkdir()
        script = r.pop("script", None)
        if script is not None:
            (d / "train.py").write_text(script)
        r["dir"] = str(d)
    (session / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    (session / "_budget.json").write_text(json.dumps(budget))
    (session / "_cv_config.json").write_text(
        json.dumps({"n_splits": 5, "n_repeats": 1})
    )
    return session


def _ok(name: str, score: float, description: str, **extra: object) -> dict:
    return {
        "name": name,
        "status": "success",
        "metrics": {"score": score},
        "description": description,
        "timestamp": "2026-11-24T10:00:00+00:00",
        **extra,
    }


def _churn(tmp_path: Path) -> Path:
    return _session(
        tmp_path,
        [
            _ok("001_baseline", 0.80, "Baseline, no preprocessing", script=TEMPLATE),
            _ok(
                "002_ratio",
                0.82,
                "Adds a | ratio",
                script=TEMPLATE + "X['ratio'] = X.a / X.b\n",
            ),
            {
                "name": "003_bad",
                "status": "error",
                "metrics": {"error": "KeyError: id"},
                "script": TEMPLATE + "X['id'] = X.id\n",
            },
            _ok(
                "004_ratio_bins",
                0.79,
                "Bins <age> on top of 002",
                script=TEMPLATE + "X['ratio'] = X.a / X.b\nX['bins'] = cut(X.age)\n",
                ensemble={
                    "score": 0.84,
                    "size": 2,
                    "weights": {"001_baseline": 1, "002_ratio": 3},
                },
            ),
        ],
        metric="roc_auc",
        greater_is_better=True,
        max_iterations=4,
    )


def test__facts__scores_changes_counts_and_the_final_ensemble(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path), task="classification")
    by_id = {e["id"]: e for e in facts["experiments"]}

    assert facts["metric"]["name"] == "ROC AUC"
    assert facts["baseline"]["score_text"] == "0.8000"
    assert (
        facts["best"]["id"] == "002_ratio"
        and facts["best"]["change_text"] == "+0.0200 (2.5% better)"
    )
    assert facts["final"]["kind"] == "ensemble"
    assert facts["final"]["score_text"] == "0.8400"
    assert facts["final"]["change_text"] == "+0.0400 (5.0% better)"
    assert [(m["id"], m["share_text"]) for m in facts["final"]["members"]] == [
        ("002_ratio", "75%"),
        ("001_baseline", "25%"),
    ]
    assert facts["counts"] == {
        "experiments": 4,
        "better": 1,
        "not_better": 1,
        "failed": 1,
    }
    assert by_id["003_bad"]["score_text"] == "failed"
    assert by_id["003_bad"]["error"] == "KeyError: id"
    assert by_id["004_ratio_bins"]["change_text"] == "-0.0100 (1.3% worse)"
    assert by_id["002_ratio"]["new_best"] and not by_id["004_ratio_bins"]["new_best"]


def test__facts__diff_is_against_the_closest_earlier_script(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path))
    diff = {e["id"]: e["diff"] for e in facts["experiments"]}

    assert diff["001_baseline"] is None
    # The template and 001_baseline's script are the same: the oldest wins.
    assert diff["002_ratio"]["against"] == "baseline"
    assert diff["004_ratio_bins"]["against"] == "002_ratio"
    assert diff["004_ratio_bins"]["added"] == 1
    assert diff["004_ratio_bins"]["removed"] == 0
    assert "+X['bins'] = cut(X.age)" in diff["004_ratio_bins"]["lines"]


def test__facts__failed_first_run__first_scored_run_is_the_baseline(
    tmp_path: Path,
) -> None:
    session = _session(
        tmp_path,
        [
            {
                "name": "001_baseline",
                "status": "error",
                "metrics": {"error": "timeout"},
            },
            _ok("002_ratio", 0.80, "Adds a ratio"),
            _ok("003_bins", 0.84, "Bins age"),
        ],
        metric="roc_auc",
        greater_is_better=True,
    )

    facts = build_facts(session)

    assert facts["baseline"]["id"] == "002_ratio"
    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["change_text"] == "+0.0400 (5.0% better)"


def test__facts__lower_is_better__the_difference_keeps_its_sign(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        [_ok("001_baseline", 10.0, "Baseline"), _ok("002_logs", 9.0, "Logs")],
        metric="rmse",
        greater_is_better=False,
    )

    facts = build_facts(session, task="regression")

    assert (
        facts["best"]["id"] == "002_logs"
        and facts["best"]["change_text"] == "-1.00 (10.0% better)"
    )
    assert facts["metric"]["direction"] == "lower is better"


def _oof(session: Path, name: str, p1: list[list[float]]) -> None:
    """An experiment's saved out-of-fold chances of class 1, one list per repeat."""
    stack = np.array(p1)
    np.save(session / name / "oof_probas.npy", np.stack([1 - stack, stack], axis=2))
    np.save(session / name / "oof_indices.npy", np.arange(stack.shape[1]))


def test__facts__diagnostics_from_the_final_ensembles_members(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    y = np.array([0, 1, 1, 0, 1, 0])
    (session.parent / "train.csv").write_text(
        "a,target\n" + "".join(f"{i},{v}\n" for i, v in enumerate(y))
    )
    # The ensemble: 001_baseline 25%, 002_ratio 75%; two repeats each, averaged.
    _oof(session, "001_baseline", [[0.1, 0.9, 0.3, 0.6, 0.8, 0.2]] * 2)
    _oof(
        session,
        "002_ratio",
        [[0.0, 1.0, 0.4, 0.5, 0.9, 0.1], [0.2, 0.8, 0.4, 0.7, 0.7, 0.3]],
    )

    facts = build_facts(session, task="classification")
    d = facts["diagnostics"]

    assert facts["rows"] == 6 and facts["columns"] == 1
    assert d["kind"] == "binary" and d["positive"] == "1" and d["source"] == "ensemble"
    # Row 3: 0.25 * 0.3 + 0.75 * 0.4 = 0.375 -> predicted 0 although it is 1.
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (2, 1, 1, 2)
    assert d["caught_text"] == "67%" and d["right_text"] == "67%"
    assert sum(b["rows"] for b in d["calibration"]) == 6


def test__facts__y_given__train_csv_not_read(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    _oof(session, "001_baseline", [[0.9, 0.1]])
    _oof(session, "002_ratio", [[0.8, 0.3]])

    facts = build_facts(session, task="classification", y=np.array([1, 0]))

    assert facts["rows"] == 2 and facts["diagnostics"]["tp"] == 1


def test__facts__excluded_best_and_no_ensemble__the_model_autofit_built(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = _churn(tmp_path)
    steering.write_control(
        session.parent, ensemble={"pin": [], "exclude": ["002_ratio"]}
    )

    facts = build_facts(session, use_ensemble=False)

    # The best experiment is still 002, but the saved model retrains 001.
    assert facts["best"]["id"] == "002_ratio"
    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["members"][0]["id"] == "001_baseline"


def test__facts__final_model_json__names_the_final_model(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    (session / "final_model.json").write_text(
        json.dumps({"best": "002_ratio", "weights": None, "score": None})
    )

    facts = build_facts(session)

    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["score_text"] == "0.8200"


def test__facts__a_script_outside_the_session__not_read(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "train.py").write_text("SECRET = 1\n")
    records = (session / "experiments.jsonl").read_text().splitlines()
    moved = json.loads(records[1])
    moved["dir"] = str(outside)
    records[1] = json.dumps(moved)
    (session / "experiments.jsonl").write_text("\n".join(records) + "\n")

    facts = build_facts(session)

    assert facts["experiments"][1]["diff"] is None
    assert "SECRET" not in json.dumps(facts)


def test__render_html__sections_and_agent_text_escaped(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path), labels={"session_id": "ab12cd"})
    facts["text"] = template_text(facts)

    page = render_html(facts)

    assert page.startswith("<!doctype html>") and "<script" not in page
    for heading in (
        "What happened",
        "Every experiment, in the order it ran",
        "The final ensemble",
        "What the agent tried",
        "Use the model",
    ):
        assert heading in page
    assert "Bins &lt;age&gt; on top of 002" in page
    assert "against 002_ratio, the script it started from" in page
    assert "autofit predict -s ab12cd" in page
    assert "template text" in page


def test__scores_chart__a_far_worse_run_is_pinned_to_the_edge() -> None:
    points = [
        {"number": i + 1, "score": s, "label": f"{i + 1}"}
        for i, s in enumerate([0.890, 0.891, 0.889, 0.892, 0.850, 0.893])
    ]

    svg = scores_chart(points, baseline=0.890, final=0.895)

    # Its score is printed by its marker, and the axis does not reach down to it.
    assert ">0.8500</text>" in svg
    assert not any(f">0.85{d}" in svg for d in range(1, 10))


def test__save_report__page_and_facts__no_markdown(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    out = tmp_path / "project" / "autofit-report-ab12cd.md"  # an old session's path

    path = save_report(session, out)

    assert path == out.with_suffix(".html") and path.is_file()
    assert not out.exists() and not (session / "report.md").exists()
    assert (session / "report.html").read_text() == path.read_text()
    facts = json.loads((session / "report_facts.json").read_text())
    assert facts["text"]["source"] == "template"
    assert facts["final"]["score_text"] == "0.8400"


def test__change_text__difference_in_units_then_percent_better_or_worse() -> None:
    assert change_text(0.82, 0.80, True) == "+0.0200 (2.5% better)"
    # The difference keeps its sign: an RMSE that drops is better.
    assert change_text(9.0, 10.0, False) == "-1.00 (10.0% better)"
    assert change_text(11.0, 10.0, False) == "+1.00 (10.0% worse)"
    assert change_text(0.80, 0.80, True) == "±0.0000 (±0.00%)"
    # Under 1%, two decimals: a small gain on a large MAE is not "no change".
    assert change_text(1102.98, 1103.53, False) == "-0.55 (0.05% better)"
    assert change_text(0.6836, 0.6828, True) == "+0.0008 (0.12% better)"
    assert change_text(1.01, 1.0, False) == "+0.0100 (1.0% worse)"
    assert change_text(None, 0.80, True) == ""
    # A change too small for the usual decimals gets more, never a ±0.
    assert change_text(0.50004, 0.5, True) == "+0.00004 (0.01% better)"
    assert change_text(14.996, 15.0, False) == "-0.004 (0.03% better)"
    # A baseline of 0 has no percent; the difference and its direction remain.
    assert change_text(0.5, 0.0, True) == "+0.5000 (better)"
    assert change_text(0.5, 0.0, False) == "+0.5000 (worse)"
    assert change_text(0.0, 0.0, True) == "±0.0000"


def test__numbers_in__better_or_worse_is_the_sign_of_a_percent() -> None:
    assert numbers_in("2.5% better, 1.3% worse, 4% of rows") == {"+2.5%", "-1.3%", "4%"}
    # A sign that says the opposite of its word matches no fact.
    assert numbers_in("+2.5% worse") == {"+2.5% worse"}
    assert numbers_in("+2.5% better, −1.3% worse") == {"+2.5%", "-1.3%"}


def test__facts__user_chose_single_model__final_is_the_best_alone(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = _churn(tmp_path)
    steering.write_control(session.parent, ensemble={"single": True})

    facts = build_facts(session)
    facts["text"] = template_text(facts)
    page = render_html(facts)
    ensemble_page = render_html(
        {**build_facts(_churn(tmp_path / "e")), "text": facts["text"]}
    )

    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["members"][0]["id"] == "002_ratio"
    # No experiment is marked as a member, so the legend names no such mark.
    assert "in the final ensemble" not in page
    assert "in the final ensemble" in ensemble_page
