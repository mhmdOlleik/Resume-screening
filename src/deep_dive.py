"""
Optional extra LLM call: a hiring-manager briefing for a top candidate.

Same three-beat pattern as extractor.py — build a tool whose input_schema is a
Pydantic model (DeepDiveReport), force that tool via tool_choice, then validate
the tool_use block back into the model. The difference from extractor.py is the
input: like scorer.py and critique.py, we send the JD as a cached block so that
deep-diving several top candidates against the same JD only pays its input
tokens once.

This call is meant to run on only the top few candidates after ranking — see
how main.py selects them — so it is the place to spend a few extra tokens on a
richer, manager-facing narrative.
"""

from anthropic import Anthropic

from src.models import DeepDiveReport, ScoredCandidate, ScoreReport
from src.prompts import DEEP_DIVE_SYSTEM_PROMPT

DEFAULT_MODEL = "claude-sonnet-4-6"
DEEP_DIVE_TOOL_NAME = "record_deep_dive"

# How many top-ranked candidates get a deep dive. Kept small on purpose — the
# deep dive is one LLM call each, and a manager only reads the shortlist.
TOP_N_DEEP_DIVE = 3


def generate_deep_dive(
    client: Anthropic,
    scored: ScoredCandidate,
    jd: str,
    model: str = DEFAULT_MODEL,
) -> DeepDiveReport:
    """Write a hiring-manager deep dive for one (already scored) candidate."""

    tool = {
        "name": DEEP_DIVE_TOOL_NAME,
        "description": "Record a hiring-manager briefing: summary, pros, cons, interview questions.",
        "input_schema": DeepDiveReport.model_json_schema(),
    }

    # Rebuild the scores the evaluator produced so the briefing can lean on
    # them, serialized cleanly.
    scores = ScoreReport(
        skills_match=scored.skills_match,
        experience_match=scored.experience_match,
        role_relevance=scored.role_relevance,
        overall_fit=scored.overall_fit,
        reasoning=scored.reasoning,
        gaps=scored.gaps,
    )

    user_content = [
        # Same JD caching trick as scorer.py / critique.py — the JD tokens are
        # served from cache after the first top candidate.
        {
            "type": "text",
            "text": f"<job_description>\n{jd}\n</job_description>",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"<candidate_profile>\n{scored.profile.model_dump_json(indent=2)}\n</candidate_profile>",
        },
        {
            "type": "text",
            "text": f"<scores>\n{scores.model_dump_json(indent=2)}\n</scores>",
        },
    ]

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=DEEP_DIVE_SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": DEEP_DIVE_TOOL_NAME},
        messages=[{"role": "user", "content": user_content}],
    )

    tool_use = next(block for block in response.content if block.type == "tool_use")
    return DeepDiveReport.model_validate(tool_use.input)
