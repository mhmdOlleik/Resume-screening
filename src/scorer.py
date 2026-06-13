from anthropic import Anthropic
from src.models import CandidateProfile,ScoredCandidate,DimensionScore,ScoreReport
from src.prompts import SCORING_SYSTEM_PROMPT
DEFAULT_MODEL="claude-sonnet-4-6"


def _score_report(
        client:Anthropic,
        profile:CandidateProfile,
        jd:str,
        model=DEFAULT_MODEL,
):
    """One scoring LLM call. Returns the raw ScoreReport.

    Split out so the bias auditor can re-use it to score swapped variants.
    """
    tool={
    "name":"record_score",
    "description":"this is to score a resumee against a jd ",
    "input_schema":ScoreReport.model_json_schema()


}

    profile_text = profile.model_dump_json(indent=2)

    # Two content blocks: the JD is cached (cache_control: ephemeral) so that
    # scoring many resumes against the same JD only pays its input tokens once,
    # followed by the per-candidate profile.
    content = [
        {
            "type": "text",
            "text": f"<job_description>\n{jd}\n</job_description>",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"<candidate_profile>\n{profile_text}\n</candidate_profile>",
        },
    ]

    response=client.messages.create(
        model=model,
        max_tokens=2048,
        tools=[tool],
        tool_choice={"type": "tool", "name":"record_score"},
        system=SCORING_SYSTEM_PROMPT ,
        messages=[{"role": "user", "content": content}],
    )

    tool_use = next(block for block in response.content if block.type == "tool_use")
    return ScoreReport.model_validate(tool_use.input)


def score_candidate(
        client:Anthropic,
        profile:CandidateProfile,
        jd:str,
        source_file,
        model=DEFAULT_MODEL

):
    report = _score_report(client, profile, jd, model)

    return ScoredCandidate(
        profile=profile,
        skills_match=report.skills_match,
        experience_match=report.experience_match,
        role_relevance=report.role_relevance,
        overall_fit=report.overall_fit,
        reasoning=report.reasoning,
        gaps=report.gaps,
        source_file=source_file,
    )
