"""Tests for deep_dive.py — mocks the Anthropic client, no real API calls."""

from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.deep_dive import DEEP_DIVE_TOOL_NAME, generate_deep_dive
from src.models import (
    CandidateProfile,
    DeepDiveReport,
    DimensionScore,
    Gap,
    Role,
    ScoredCandidate,
)
from src.prompts import DEEP_DIVE_SYSTEM_PROMPT


# Same fake-response helper shape as test_extractor.py: a response whose
# `.content` is a list with one tool_use block carrying `.input`.
def _fake_response(tool_input: dict) -> MagicMock:
    block = MagicMock(type="tool_use", input=tool_input)
    response = MagicMock()
    response.content = [block]
    return response


def _scored() -> ScoredCandidate:
    return ScoredCandidate(
        profile=CandidateProfile(
            name="Alice Chen",
            years_experience=5.0,
            skills=["Python", "SQL"],
            past_roles=[
                Role(
                    title="Backend Engineer",
                    company="Acme",
                    duration_months=24,
                    description="Worked on APIs.",
                )
            ],
            education=["BS Computer Science"],
            raw_summary="I build backend systems.",
        ),
        skills_match=DimensionScore(score=85, reasoning="Strong Python."),
        experience_match=DimensionScore(score=80, reasoning="Five years."),
        role_relevance=DimensionScore(score=88, reasoning="Backend focus."),
        overall_fit=DimensionScore(score=86, reasoning="Good fit."),
        reasoning="Solid backend candidate. Worth interviewing.",
        gaps=[Gap(category="skill", detail="No Kafka experience")],
        source_file="alice.pdf",
    )


_VALID_INPUT = {
    "summary": "Alice is a strong backend engineer with five years of Python.",
    "pros": ["Deep Python experience", "Relevant backend roles"],
    "cons": ["No streaming/Kafka experience"],
    "interview_questions": [
        "Walk through a high-throughput API you designed.",
        "How would you approach a Kafka-based pipeline?",
    ],
}


def test_generate_deep_dive_returns_validated_report() -> None:
    client = MagicMock()
    client.messages.create.return_value = _fake_response(_VALID_INPUT)

    report = generate_deep_dive(client, _scored(), jd="JD TEXT")

    assert isinstance(report, DeepDiveReport)
    assert report.pros == ["Deep Python experience", "Relevant backend roles"]
    assert len(report.interview_questions) == 2


def test_generate_deep_dive_sends_correct_request() -> None:
    client = MagicMock()
    client.messages.create.return_value = _fake_response(_VALID_INPUT)

    generate_deep_dive(client, _scored(), jd="JD TEXT", model="claude-test-model")

    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-test-model"
    assert kwargs["system"] == DEEP_DIVE_SYSTEM_PROMPT
    assert kwargs["tool_choice"] == {"type": "tool", "name": DEEP_DIVE_TOOL_NAME}
    assert kwargs["tools"][0]["name"] == DEEP_DIVE_TOOL_NAME
    assert kwargs["tools"][0]["input_schema"] == DeepDiveReport.model_json_schema()
    # The JD is sent as a cached content block, like scorer.py / critique.py.
    content = kwargs["messages"][0]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "JD TEXT" in content[0]["text"]


def test_generate_deep_dive_raises_when_llm_returns_invalid_data() -> None:
    bad_input = {"summary": "only a summary"}  # missing required list fields
    client = MagicMock()
    client.messages.create.return_value = _fake_response(bad_input)

    with pytest.raises(ValidationError):
        generate_deep_dive(client, _scored(), jd="JD TEXT")
