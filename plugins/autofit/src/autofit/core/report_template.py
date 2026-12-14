"""Deterministic report text built from recorded experiment facts."""

from __future__ import annotations


def with_counts(groups: list[dict], facts: dict) -> list[dict]:
    """Attach tried, better, and failed counts to each outcome group."""
    by_id = {e["id"]: e for e in facts.get("experiments") or []}
    result = []
    for group in groups:
        members = [
            by_id[name]
            for name in group.get("experiments") or []
            if name in by_id
        ]
        result.append(
            {
                **group,
                "tried": len(members),
                "better": sum(1 for e in members if e["beats_baseline"]),
                "failed": sum(1 for e in members if e["score"] is None),
            }
        )
    return result


def template_text(facts: dict) -> dict:
    """Summarize results without a language-model request."""
    counts = facts.get("counts") or {}
    best = facts.get("best") or {}
    final = facts.get("final") or {}
    summary = [
        f"{counts.get('experiments', 0)} experiments, the baseline included: "
        f"{counts.get('better', 0)} scored better than the baseline, "
        f"{counts.get('not_better', 0)} did not"
        + (f", {counts['failed']} failed" if counts.get("failed") else "")
        + "."
    ]
    if best and final:
        what = (
            f"Final ensemble: {len(final.get('members') or [])} experiments"
            if final.get("kind") == "ensemble"
            else "Final model: the best experiment"
        )
        summary.append(
            f"Best experiment: {best['id']}, {best['score_text']}"
            + (
                f", {best['change_text']}"
                if best.get("change_text") not in ("", "baseline")
                else ""
            )
            + f". {what}, {final['score_text']}"
            + (f", {final['change_text']}" if final.get("change_text") else "")
            + "."
        )
    experiments = [e for e in facts.get("experiments") or [] if not e.get("baseline")]
    outcomes = [
        (
            "Better than the baseline",
            "Scored better than plain TabPFN.",
            lambda e: e["beats_baseline"],
        ),
        (
            "Not better than the baseline",
            "Scored the same as plain TabPFN or worse.",
            lambda e: e["beats_baseline"] is False,
        ),
        ("Failed", "Ended with an error before a score.", lambda e: e["score"] is None),
    ]
    groups = []
    for title, line, belongs in outcomes:
        members = [e["id"] for e in experiments if belongs(e)]
        if members:
            groups.append({"title": title, "line": line, "experiments": members})
    return {
        "source": "template",
        "model": None,
        "note": None,
        "summary": summary,
        "groups": with_counts(groups, facts),
    }
