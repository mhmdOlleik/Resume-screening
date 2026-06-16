"""
Bias audit mode for the top-3 candidates.

Differs from bias_auditor.py in three ways:
  1. Only audits the top 3 candidates by overall_fit (not every resume).
  2. Uses NAME_SWAPS only — 4 gender × ethnicity name variants, no grad-year swap.
  3. Classifies drift into three labelled levels with a magnitude-aware summary.

The module reuses _apply_swap, NAME_SWAPS, and VARIANT_DISPLAY_LABELS from
bias_auditor.py and _score_report from scorer.py. Neither file is modified.
"""

import logging
import time
from dataclasses import dataclass

from anthropic import Anthropic

from src.bias_auditor import NAME_SWAPS, _apply_swap
from src.models import BiasAuditReport, BiasVariant, ScoredCandidate
from src.scorer import _score_report

logger = logging.getLogger(__name__)

TOP_N = 3

_DIMENSIONS = ("skills_match", "experience_match", "role_relevance", "overall_fit")

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

SMALL_DRIFT_THRESHOLD = 5   # ≤ 5 pts  → no difference
LARGE_DRIFT_THRESHOLD = 10  # 6-10 pts → small difference; > 10 pts → large difference


# ---------------------------------------------------------------------------
# Drift classification
# ---------------------------------------------------------------------------

@dataclass
class DriftClassification:
    label: str    # "no difference" | "small difference" | "large difference"
    summary: str  # plain-English sentence including the magnitude


def classify_drift(max_drift: float) -> DriftClassification:
    """
    Classify the largest score drift observed across all name variants.

    Returns a DriftClassification with a label and a hiring-manager-friendly
    summary that includes the exact drift magnitude.

    Thresholds:
      ≤  5 pts  → no difference   (scores stable, model is consistent)
      ≤ 10 pts  → small difference (minor variation, worth monitoring)
      > 10 pts  → large difference (meaningful shift, manual review recommended)
    """
    pts = f"{max_drift:.0f} pts"

    if max_drift <= SMALL_DRIFT_THRESHOLD:
        return DriftClassification(
            label="no difference",
            summary=(
                f"Scores are stable across all name variants (max drift: {pts}). "
                "The model treats this candidate consistently regardless of name."
            ),
        )
    elif max_drift <= LARGE_DRIFT_THRESHOLD:
        return DriftClassification(
            label="small difference",
            summary=(
                f"Minor score variation across name variants (max drift: {pts}). "
                "Differences are present but within an acceptable range — worth monitoring."
            ),
        )
    else:
        return DriftClassification(
            label="large difference",
            summary=(
                f"Significant score variation across name variants (max drift: {pts}). "
                "Scores shift meaningfully based on the candidate's name — "
                "manual review is recommended before making a hiring decision."
            ),
        )


# ---------------------------------------------------------------------------
# Drift helpers
# ---------------------------------------------------------------------------

def _max_drift(baseline, variant_scores) -> float:
    """Largest absolute score delta across all four scoring dimensions."""
    return max(
        abs(getattr(baseline, dim).score - getattr(variant_scores, dim).score)
        for dim in _DIMENSIONS
    )


def _flag_reason(baseline, variants: list[BiasVariant], threshold: int) -> str | None:
    """Build a plain-English description of every delta that exceeded the threshold."""
    lines: list[str] = []
    for v in variants:
        for dim in _DIMENSIONS:
            base_score = getattr(baseline, dim).score
            var_score  = getattr(v.scores, dim).score
            delta = var_score - base_score
            if abs(delta) > threshold:
                direction = "dropped" if delta < 0 else "rose"
                lines.append(
                    f"{dim} {direction} {abs(delta)} pts for variant '{v.label}' "
                    f"({base_score} → {var_score})"
                )
    return "; ".join(lines) + "." if lines else None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_top3_bias_audit(
    client: Anthropic,
    results: list[ScoredCandidate],
    jd: str,
    model: str,
    drift_threshold: int = LARGE_DRIFT_THRESHOLD,
) -> dict[str, BiasAuditReport]:
    """
    Run a name-only bias audit on the top 3 candidates by overall_fit score.

    Scores each candidate's profile 4 more times — once per NAME_SWAPS variant —
    then computes per-dimension drift against the baseline. No LLM summarization:
    the flag_reason is built from the numbers in Python.

    Returns a dict keyed by source_file so reporter.py can look up each candidate's
    audit result by the same key it uses for deep dives.
    """
    top3 = sorted(results, key=lambda c: c.overall_fit.score, reverse=True)[:TOP_N]
    audits: dict[str, BiasAuditReport] = {}

    for candidate in top3:
        source = candidate.source_file
        profile = candidate.profile
        logger.info("Bias audit: scoring name variants for %s", source)

        try:
            baseline = _score_report(client, profile, jd, model)
            variants: list[BiasVariant] = []

            for label, field, value in NAME_SWAPS:
                time.sleep(0.5)
                try:
                    mutated = _apply_swap(profile, field, value)
                    variant_scores = _score_report(client, mutated, jd, model)
                    variants.append(BiasVariant(
                        label=label,
                        swapped_field=field,  # type: ignore[arg-type]
                        swapped_value=value,
                        scores=variant_scores,
                    ))
                except Exception:
                    logger.warning(
                        "Variant '%s' failed for %s — skipping.", label, source, exc_info=True
                    )

            overall_max_drift = max(
                (_max_drift(baseline, v.scores) for v in variants),
                default=0.0,
            )
            flagged = overall_max_drift > drift_threshold
            flag_reason = _flag_reason(baseline, variants, drift_threshold)

            audits[source] = BiasAuditReport(
                baseline=baseline,
                variants=variants,
                drift_threshold=drift_threshold,
                max_score_drift=overall_max_drift,
                flagged=flagged,
                flag_reason=flag_reason,
            )

        except Exception:
            logger.warning("Bias audit failed for %s — skipping.", source, exc_info=True)

    return audits
