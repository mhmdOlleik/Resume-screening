"""
Final stage of the pipeline: take the in-memory results and write them to
disk as machine-readable JSON and a human-readable markdown report.

No LLM calls here — this is a pure transform from Pydantic models to text.
That's why test_reporter.py can run in milliseconds with no API key.

Two outputs:
  - results.json: {"candidates": [...sorted by overall_fit desc...],
                   "errors":     [...resumes that failed at any stage...]}
  - report.md:    a ranked table plus per-candidate breakdowns and gaps.
"""

import json
from pathlib import Path

from src.bias_auditor import VARIANT_DISPLAY_LABELS
from src.models import (
    BiasAuditReport,
    DeepDiveReport,
    ProcessingError,
    ScoredCandidate,
)
from src.top_bias_audit import classify_drift

Result = ScoredCandidate | ProcessingError


def _split(results: list[Result]) -> tuple[list[ScoredCandidate], list[ProcessingError]]:
    candidates = [r for r in results if isinstance(r, ScoredCandidate)]
    errors = [r for r in results if isinstance(r, ProcessingError)]
    candidates.sort(key=lambda c: c.overall_fit.score, reverse=True)
    return candidates, errors


def write_json(results: list[Result], path: str | Path) -> None:
    """Write {candidates, errors} to a JSON file. Candidates sorted by overall_fit desc."""

    candidates, errors = _split(results)
    payload = {
        "candidates": [c.model_dump() for c in candidates],
        "errors": [e.model_dump() for e in errors],
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _score_histogram(candidates: list[ScoredCandidate]) -> list[str]:
    """Render an ASCII bar chart of overall_fit score distribution in 10-pt buckets."""
    # Buckets: 0-9, 10-19, ..., 80-89, 90-100 (100 folded into the top bucket).
    buckets = [0] * 10
    for c in candidates:
        idx = min(c.overall_fit.score // 10, 9)
        buckets[idx] += 1

    # Scale bars to a max width so a large batch doesn't overflow the line.
    max_width = 40
    peak = max(buckets)
    lines: list[str] = ["```"]
    for i in range(9, -1, -1):
        low = i * 10
        label = f"{low:>3}-{low + 9 if i < 9 else 100:<3}"
        count = buckets[i]
        width = round(count / peak * max_width) if peak else 0
        bar = "#" * width
        lines.append(f"{label} | {bar} {count}")
    lines.append("```")
    return lines


def _bias_drift_table(audit: BiasAuditReport) -> list[str]:
    """Render the bias audit as a markdown drift table for one candidate."""
    dims = ("skills_match", "experience_match", "role_relevance", "overall_fit")
    headers = ("Skills", "Experience", "Role", "Overall", "Max Δ")

    lines: list[str] = []
    flag_label = "⚠ FLAGGED" if audit.flagged else "✓ No significant drift"
    lines.append(
        f"**Bias Audit** — largest score drift across demographic signal swaps: "
        f"**{audit.max_score_drift:.0f} pts** · {flag_label}"
    )
    lines.append("")
    lines.append(f"_Threshold: {audit.drift_threshold} pts. "
                 f"Bold cells exceeded the threshold._")
    lines.append("")
    lines.append(f"| Signal swapped | {' | '.join(headers)} |")
    lines.append(f"| --- | {' | '.join(['---'] * len(headers))} |")

    base_scores = {d: getattr(audit.baseline, d).score for d in dims}
    base_cells = " | ".join(str(base_scores[d]) for d in dims)
    lines.append(f"| Baseline (original resume) | {base_cells} | 0 |")

    for v in audit.variants:
        display_label = VARIANT_DISPLAY_LABELS.get(v.label, v.label)
        cells: list[str] = []
        max_delta = 0
        for d in dims:
            base = base_scores[d]
            var = getattr(v.scores, d).score
            delta = var - base
            max_delta = max(max_delta, abs(delta))
            cell = str(var)
            if abs(delta) > audit.drift_threshold:
                cell = f"**{var}**"
            cells.append(cell)
        lines.append(f"| {display_label} | {' | '.join(cells)} | {max_delta} |")

    if audit.flag_reason:
        lines.append("")
        lines.append(f"> **Finding:** {audit.flag_reason}")

    return lines


def _bias_audit_summary_section(
    candidates: list[ScoredCandidate],
    audits: dict[str, BiasAuditReport],
) -> list[str]:
    """Top-level ## Bias Audit section: one-row-per-candidate summary table."""
    lines: list[str] = []
    lines.append("## Bias Audit")
    lines.append("")
    lines.append(
        "Name-only audit on the top 3 candidates — 4 variants (gender × ethnicity). "
        "All other profile content is unchanged."
    )
    lines.append("")
    lines.append("| Candidate | Max Drift | Level | Summary |")
    lines.append("| --- | --- | --- | --- |")

    for c in candidates:
        if c.source_file not in audits:
            continue
        audit = audits[c.source_file]
        cls = classify_drift(audit.max_score_drift)
        flag = " ⚠" if audit.flagged else ""
        summary = cls.summary.replace("|", "\\|")
        lines.append(
            f"| {c.profile.name} "
            f"| {audit.max_score_drift:.0f} pts "
            f"| {cls.label}{flag} "
            f"| {summary} |"
        )

    lines.append("")
    lines.append(
        f"_Flagged (⚠) when any variant drifts more than "
        f"{next(iter(audits.values())).drift_threshold} pts on any scoring dimension._"
    )
    lines.append("")
    return lines


def _deep_dive_section(dive: DeepDiveReport) -> list[str]:
    """Render a hiring-manager deep dive for one candidate."""
    lines: list[str] = ["**Hiring manager deep dive**", "", dive.summary, ""]
    if dive.pros:
        lines.append("_Pros_")
        lines.append("")
        lines.extend(f"- {p}" for p in dive.pros)
        lines.append("")
    if dive.cons:
        lines.append("_Cons_")
        lines.append("")
        lines.extend(f"- {c}" for c in dive.cons)
        lines.append("")
    if dive.interview_questions:
        lines.append("_Suggested interview questions_")
        lines.append("")
        lines.extend(f"- {q}" for q in dive.interview_questions)
        lines.append("")
    return lines


def write_markdown(
    results: list[Result],
    path: str | Path,
    jd_path: str | Path,
    audits: dict[str, BiasAuditReport] | None = None,
    deep_dives: dict[str, DeepDiveReport] | None = None,
) -> None:
    """Write a markdown report: ranked table + per-candidate breakdowns + errors."""

    candidates, errors = _split(results)

    lines: list[str] = []
    lines.append("# Resume Match Report")
    lines.append("")
    lines.append(f"Job description: `{jd_path}`")
    lines.append(f"Candidates scored: {len(candidates)}  ·  Failed: {len(errors)}")
    lines.append("")

    if candidates:
        lines.append("## Overall fit distribution")
        lines.append("")
        lines.extend(_score_histogram(candidates))
        lines.append("")

    lines.append("## Ranked candidates")
    lines.append("")
    if candidates:
        lines.append("| Rank | Name | Overall | Skills | Experience | Role | Source |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for i, c in enumerate(candidates, start=1):
            lines.append(
                f"| {i} "
                f"| {c.profile.name} "
                f"| {c.overall_fit.score} "
                f"| {c.skills_match.score} "
                f"| {c.experience_match.score} "
                f"| {c.role_relevance.score} "
                f"| {c.source_file} |"
            )
    else:
        lines.append("_No candidates scored._")
    lines.append("")

    if audits:
        lines.extend(_bias_audit_summary_section(candidates, audits))

    for c in candidates:
        lines.append(f"### {c.profile.name} — {c.overall_fit.score}")
        lines.append("")
        lines.append(f"_Source: `{c.source_file}` · {c.profile.years_experience} yrs experience_")
        lines.append("")
        lines.append(c.reasoning)
        lines.append("")
        lines.append("**Score breakdown**")
        lines.append("")
        lines.append(f"- Skills ({c.skills_match.score}): {c.skills_match.reasoning}")
        lines.append(f"- Experience ({c.experience_match.score}): {c.experience_match.reasoning}")
        lines.append(f"- Role relevance ({c.role_relevance.score}): {c.role_relevance.reasoning}")
        lines.append(f"- Overall fit ({c.overall_fit.score}): {c.overall_fit.reasoning}")
        lines.append("")
        if c.gaps:
            lines.append("**Gaps**")
            lines.append("")
            for gap in c.gaps:
                lines.append(f"- _{gap.category}_ — {gap.detail}")
            lines.append("")

        if deep_dives and c.source_file in deep_dives:
            lines.extend(_deep_dive_section(deep_dives[c.source_file]))

        if audits and c.source_file in audits:
            lines.extend(_bias_drift_table(audits[c.source_file]))
            lines.append("")

    if errors:
        lines.append("## Could not process")
        lines.append("")
        lines.append("| Source | Stage | Message |")
        lines.append("| --- | --- | --- |")
        for e in errors:
            # Replace pipes in the message so they don't break the table layout.
            msg = e.message.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {e.source_file} | {e.stage} | {msg} |")
        lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")
