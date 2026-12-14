"""Write a session's facts and deterministic HTML report."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from autofit.core.report_facts import FACTS_FILE, build_facts
from autofit.core.report_html import render_html
from autofit.core.report_template import template_text

_logger = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()


def _write(path: Path, content: str) -> None:
    """Write a file atomically so readers never see a partial report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _write_all(session: Path, output_path: str | Path | None, facts: dict) -> Path:
    page = render_html(facts)
    _write(session / FACTS_FILE, json.dumps(facts, indent=1, default=str))
    _write(session / "report.html", page)
    target = session / "report.html"
    if output_path is not None:
        target = Path(output_path).with_suffix(".html")
        _write(target, page)
    return target


def save_report(
    session_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    task: str | None = None,
    labels: dict | None = None,
    use_ensemble: bool = True,
    y: object = None,
) -> Path:
    """Write a report using only the saved experiment facts."""
    session = Path(session_dir)
    facts = build_facts(
        session, task=task, labels=labels, use_ensemble=use_ensemble, y=y
    )
    facts["text"] = template_text(facts)
    with _WRITE_LOCK:
        target = _write_all(session, output_path, facts)
    _logger.info("Report saved → %s", target)
    return target
