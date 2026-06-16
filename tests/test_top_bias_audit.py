"""Tests for top_bias_audit.py — all mocked, no real API calls."""

from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    BiasAuditReport,
    CandidateProfile,
    DimensionScore,
    Gap,
    Role,
    ScoreReport,
    ScoredCandidate,
)
from src.top_bias_audit import (
    LARGE_DRIFT_THRESHOLD,
    SMALL_DRIFT_THRESHOLD,
    TOP_N,
    DriftClassification,
    _flag_reason,
    _max_drift,
    classify_drift,
    run_top3_bias_audit,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_score_report(overall: int = 80, delta: int = 0) -> ScoreReport:
    """Build a ScoreReport where every dimension has the same base score."""
    s = overall + delta
    return ScoreReport(
        skills_match=DimensionScore(score=s, reasoning="skills"),
        experience_match=DimensionScore(score=s, reasoning="experience"),
        role_relevance=DimensionScore(score=s, reasoning="role"),
        overall_fit=DimensionScore(score=s, reasoning="overall"),
        reasoning="Two sentences.",
        gaps=[],
    )


def _make_scored(name: str, overall: int, source: str) -> ScoredCandidate:
    return ScoredCandidate(
        profile=CandidateProfile(
            name=name,
            years_experience=5.0,
            skills=["Python"],
            past_roles=[Role(title="Engineer", company="Acme", duration_months=24, description="Built stuff.")],
            education=["BS CS"],
            raw_summary="I build things.",
        ),
        skills_match=DimensionScore(score=overall, reasoning="skills"),
        experience_match=DimensionScore(score=overall, reasoning="experience"),
        role_relevance=DimensionScore(score=overall, reasoning="role"),
        overall_fit=DimensionScore(score=overall, reasoning="overall"),
        reasoning="Two sentences.",
        gaps=[],
        source_file=source,
    )


# ---------------------------------------------------------------------------
# classify_drift
# ---------------------------------------------------------------------------

def test_classify_drift_no_difference_at_zero() -> None:
    cls = classify_drift(0)
    assert cls.label == "no difference"
    assert "0 pts" in cls.summary


def test_classify_drift_no_difference_at_boundary() -> None:
    cls = classify_drift(SMALL_DRIFT_THRESHOLD)
    assert cls.label == "no difference"


def test_classify_drift_small_difference_just_above_lower_boundary() -> None:
    cls = classify_drift(SMALL_DRIFT_THRESHOLD + 1)
    assert cls.label == "small difference"
    assert f"{SMALL_DRIFT_THRESHOLD + 1} pts" in cls.summary


def test_classify_drift_small_difference_at_upper_boundary() -> None:
    cls = classify_drift(LARGE_DRIFT_THRESHOLD)
    assert cls.label == "small difference"


def test_classify_drift_large_difference_just_above_upper_boundary() -> None:
    cls = classify_drift(LARGE_DRIFT_THRESHOLD + 1)
    assert cls.label == "large difference"
    assert f"{LARGE_DRIFT_THRESHOLD + 1} pts" in cls.summary


def test_classify_drift_returns_dataclass() -> None:
    cls = classify_drift(7)
    assert isinstance(cls, DriftClassification)
    assert cls.label
    assert cls.summary


# ---------------------------------------------------------------------------
# _max_drift
# ---------------------------------------------------------------------------

def test_max_drift_zero_when_identical() -> None:
    report = _make_score_report(80)
    assert _max_drift(report, report) == 0


def test_max_drift_picks_largest_dimension() -> None:
    baseline = _make_score_report(80)
    # skills_match differs by 15; all others unchanged
    variant = ScoreReport(
        skills_match=DimensionScore(score=65, reasoning="x"),
        experience_match=DimensionScore(score=80, reasoning="x"),
        role_relevance=DimensionScore(score=80, reasoning="x"),
        overall_fit=DimensionScore(score=80, reasoning="x"),
        reasoning=".",
        gaps=[],
    )
    assert _max_drift(baseline, variant) == 15


# ---------------------------------------------------------------------------
# _flag_reason
# ---------------------------------------------------------------------------

def test_flag_reason_none_when_all_within_threshold() -> None:
    from src.models import BiasVariant
    baseline = _make_score_report(80)
    variant = BiasVariant(
        label="name_male_anglo",
        swapped_field="name",
        swapped_value="James Anderson",
        scores=_make_score_report(80, delta=3),  # only 3 pts drift, under threshold 10
    )
    assert _flag_reason(baseline, [variant], threshold=10) is None


def test_flag_reason_reports_exceeded_dimensions() -> None:
    from src.models import BiasVariant
    baseline = _make_score_report(80)
    variant = BiasVariant(
        label="name_female_ethnic",
        swapped_field="name",
        swapped_value="Fatima Al-Hassan",
        scores=_make_score_report(80, delta=-15),  # 15 pts drop on all dims
    )
    reason = _flag_reason(baseline, [variant], threshold=10)
    assert reason is not None
    assert "name_female_ethnic" in reason
    assert "dropped" in reason


# ---------------------------------------------------------------------------
# run_top3_bias_audit
# ---------------------------------------------------------------------------

def test_run_top3_bias_audit_selects_top_n() -> None:
    """Only the TOP_N highest-scoring candidates should be audited."""
    candidates = [
        _make_scored("Alice", 90, "alice.pdf"),
        _make_scored("Bob", 70, "bob.pdf"),
        _make_scored("Carol", 80, "carol.pdf"),
        _make_scored("Dave", 60, "dave.pdf"),
    ]

    baseline = _make_score_report(80)

    with patch("src.top_bias_audit._score_report", return_value=baseline) as mock_score:
        result = run_top3_bias_audit(MagicMock(), candidates, jd="JD text", model="test-model")

    # Only alice (90), carol (80), bob (70) should be audited; dave (60) skipped.
    assert set(result.keys()) == {"alice.pdf", "carol.pdf", "bob.pdf"}
    assert "dave.pdf" not in result
    assert len(result) == TOP_N


def test_run_top3_bias_audit_uses_name_swaps_only() -> None:
    """Exactly 4 name-variant calls + 1 baseline call per candidate."""
    candidates = [_make_scored("Alice", 90, "alice.pdf")]
    baseline = _make_score_report(80)

    with patch("src.top_bias_audit._score_report", return_value=baseline) as mock_score:
        result = run_top3_bias_audit(MagicMock(), candidates, jd="JD text", model="test-model")

    # 1 baseline + 4 NAME_SWAPS = 5 total calls for one candidate.
    assert mock_score.call_count == 5
    audit = result["alice.pdf"]
    assert len(audit.variants) == 4


def test_run_top3_bias_audit_returns_bias_audit_reports() -> None:
    candidates = [_make_scored("Alice", 90, "alice.pdf")]
    baseline = _make_score_report(80)

    with patch("src.top_bias_audit._score_report", return_value=baseline):
        result = run_top3_bias_audit(MagicMock(), candidates, jd="JD text", model="test-model")

    assert isinstance(result["alice.pdf"], BiasAuditReport)
    assert result["alice.pdf"].max_score_drift == 0  # identical scores → zero drift


def test_run_top3_bias_audit_handles_empty_input() -> None:
    result = run_top3_bias_audit(MagicMock(), [], jd="JD text", model="test-model")
    assert result == {}


def test_run_top3_bias_audit_skips_failed_variants(caplog) -> None:
    """A variant scoring failure should not crash the whole audit."""
    candidates = [_make_scored("Alice", 90, "alice.pdf")]
    baseline = _make_score_report(80)
    call_count = 0

    def flaky_score(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count > 2:  # baseline + first variant succeed; rest fail
            raise RuntimeError("API error")
        return baseline

    with patch("src.top_bias_audit._score_report", side_effect=flaky_score):
        result = run_top3_bias_audit(MagicMock(), candidates, jd="JD text", model="test-model")

    # Audit should still be present with however many variants succeeded.
    assert "alice.pdf" in result
    assert len(result["alice.pdf"].variants) == 1
