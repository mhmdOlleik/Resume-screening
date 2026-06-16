"""
CLI entry point. Processes resumes one at a time through the pipeline:
parse -> extract -> score -> (optional critique) -> (optional bias audit).

If any stage fails for a given resume, we record a ProcessingError and
keep going — one bad PDF shouldn't crash the whole run.

Optional quality knobs (opt-in so students don't burn their API budget):
- `--self-critique`: add one more LLM call that reviews the scores.
- `--bias-audit`: re-score every candidate with demographic signals swapped
  (name, graduation year) and report score drift. Original behavior.
- `--top-bias-audit`: re-score the top 3 candidates using 4 name-only variants
  and classify drift as no / small / large difference. Challenge #11.
- `--deep-dive`: write a hiring-manager briefing for the top N candidates.
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

from src.bias_auditor import run_bias_audit
from src.critique import critique_and_maybe_revise
from src.deep_dive import TOP_N_DEEP_DIVE, generate_deep_dive
from src.extractor import DEFAULT_MODEL, extract_candidate
from src.models import BiasAuditReport, DeepDiveReport, ProcessingError, ScoredCandidate
from src.pdf_parser import parse_pdf
from src.reporter import write_json, write_markdown
from src.scorer import score_candidate
from src.top_bias_audit import TOP_N as TOP_BIAS_AUDIT_N, classify_drift, run_top3_bias_audit

Result = ScoredCandidate | ProcessingError


def process_one(
    client: Anthropic,
    pdf_path: str,
    jd: str,
    model: str,
    self_critique: bool,
    bias_audit: bool,
) -> tuple[Result, BiasAuditReport | None]:
    """Run one resume through parse -> extract -> score (-> critique) (-> bias audit).

    If any stage fails, return a ProcessingError tagged with which stage.
    The second element is the BiasAuditReport from --bias-audit, or None.
    --top-bias-audit is handled separately in run() after ranking.
    """
    name = os.path.basename(pdf_path)

    # 1. Parse the PDF
    try:
        text = parse_pdf(pdf_path)
    except Exception as e:
        return ProcessingError(source_file=name, stage="parse", message=str(e)), None

    # 2. Extract candidate info (LLM call #1)
    try:
        profile = extract_candidate(client, text, model=model)
    except Exception as e:
        print(f"  ERROR in extract: {e}")
        return ProcessingError(source_file=name, stage="extract", message=str(e)), None

    # 3. Score against the JD (LLM call #2)
    try:
        scored = score_candidate(client, profile, jd, name, model=model)
    except Exception as e:
        return ProcessingError(source_file=name, stage="score", message=str(e)), None

    # 4. Optional self-critique pass (LLM call #3)
    if self_critique:
        try:
            scored = critique_and_maybe_revise(client, scored, jd, model=model)
        except Exception as e:
            print(f"  {name}: critique failed ({e}) — keeping original scores")

    # 5. Optional bias audit — re-scores every candidate with swapped signals.
    audit: BiasAuditReport | None = None
    if bias_audit:
        try:
            audit = run_bias_audit(client, profile, jd, model=model)
            if audit.flagged:
                print(f"  {name}: bias audit FLAGGED — {audit.flag_reason}")
            else:
                print(f"  {name}: bias audit OK (max drift {audit.max_score_drift:.0f} pts)")
        except Exception as e:
            print(f"  {name}: bias audit failed ({e}) — skipping")

    return scored, audit


def run(
    jd_path: str,
    resumes_dir: str,
    output_dir: str,
    model: str,
    self_critique: bool,
    bias_audit: bool,
    top_bias_audit: bool,
    deep_dive: bool,
) -> int:
    import json

    with open(jd_path, "r") as f:
        jd = f.read()
    pdfs = sorted(
        os.path.join(resumes_dir, f)
        for f in os.listdir(resumes_dir)
        if f.lower().endswith(".pdf")
    )
    if not pdfs:
        print(f"No PDFs found in {resumes_dir}")
        return 1

    # LLM call estimate banner
    calls_per_resume = 2 + (1 if self_critique else 0)
    if bias_audit:
        from src.bias_auditor import ALL_SWAPS
        calls_per_resume += len(ALL_SWAPS)
    top_audit_calls = TOP_BIAS_AUDIT_N * 5 if top_bias_audit else 0
    print(
        f"Found {len(pdfs)} resumes. "
        f"~{calls_per_resume} LLM calls per resume "
        f"(extract=1, score=1"
        + (", critique=1" if self_critique else "")
        + (f", bias-audit={len(ALL_SWAPS)}" if bias_audit else "")
        + ")"
        + (f" + {top_audit_calls} top-bias-audit calls on top {TOP_BIAS_AUDIT_N} after ranking." if top_bias_audit else ".")
    )

    client = Anthropic()
    results: list[Result] = []
    audits: dict[str, BiasAuditReport] = {}      # --bias-audit: per-resume
    top_audits: dict[str, BiasAuditReport] = {}   # --top-bias-audit: top 3 post-ranking

    for i, pdf in enumerate(pdfs, start=1):
        pdf_name = os.path.basename(pdf)
        print(f"[{i}/{len(pdfs)}] {pdf_name}: processing...")
        result, audit = process_one(client, pdf, jd, model, self_critique, bias_audit)

        if isinstance(result, ScoredCandidate):
            print(
                f"[{i}/{len(pdfs)}] {pdf_name}: "
                f"scored {result.overall_fit.score} ({result.profile.name})"
            )
        else:
            print(f"[{i}/{len(pdfs)}] {pdf_name}: failed at {result.stage}")

        results.append(result)
        if audit is not None:
            audits[pdf_name] = audit

    # --top-bias-audit: runs after ranking, targets top 3, name variants only.
    if top_bias_audit:
        scored_only = [r for r in results if isinstance(r, ScoredCandidate)]
        if scored_only:
            print(f"\nTop-bias-audit on top {TOP_BIAS_AUDIT_N} candidates (4 name variants each)...")
            top_audits = run_top3_bias_audit(client, scored_only, jd, model=model)
            for src, a in top_audits.items():
                cls = classify_drift(a.max_score_drift)
                status = "FLAGGED" if a.flagged else "OK"
                print(f"  {src}: {status} — {cls.label}. {cls.summary}")

    # Optional deep dive
    deep_dives: dict[str, DeepDiveReport] = {}
    if deep_dive:
        scored_only = [r for r in results if isinstance(r, ScoredCandidate)]
        scored_only.sort(key=lambda c: c.overall_fit.score, reverse=True)
        top = scored_only[:TOP_N_DEEP_DIVE]
        if top:
            print(f"\nDeep dive on top {len(top)} candidate(s)...")
        for c in top:
            try:
                deep_dives[c.source_file] = generate_deep_dive(client, c, jd, model=model)
                print(f"  {c.source_file}: deep dive done ({c.profile.name})")
            except Exception as e:
                print(f"  {c.source_file}: deep dive failed ({e}) — skipping")

    os.makedirs(output_dir, exist_ok=True)
    write_json(results, os.path.join(output_dir, "results.json"))

    # report.md uses top_audits (the new challenge) when available, else per-resume audits.
    report_audits = top_audits or audits or None
    write_markdown(
        results,
        os.path.join(output_dir, "report.md"),
        jd_path,
        audits=report_audits,
        deep_dives=deep_dives or None,
    )

    if audits:
        audit_path = os.path.join(output_dir, "bias_audit.json")
        with open(audit_path, "w") as f:
            json.dump(
                [{"source_file": k, **v.model_dump()} for k, v in audits.items()],
                f,
                indent=2,
            )
        flagged = sum(1 for v in audits.values() if v.flagged)
        print(f"Bias audit: {flagged}/{len(audits)} candidates flagged. See {audit_path}")

    if top_audits:
        audit_path = os.path.join(output_dir, "top_bias_audit.json")
        with open(audit_path, "w") as f:
            json.dump(
                [{"source_file": k, **v.model_dump()} for k, v in top_audits.items()],
                f,
                indent=2,
            )
        flagged = sum(1 for v in top_audits.values() if v.flagged)
        print(f"Top-bias-audit: {flagged}/{len(top_audits)} candidates flagged. See {audit_path}")

    print(f"\nDone. Output written to {output_dir}/")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score resume PDFs against a job description.",
    )
    parser.add_argument("--jd", type=str, required=True,
                        help="Path to the job description (plain text).")
    parser.add_argument("--resumes", type=str, required=True,
                        help="Directory containing resume PDFs.")
    parser.add_argument("--output", type=str, default="output",
                        help="Directory to write results.json and report.md (default: ./output).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Claude model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--self-critique", action="store_true",
                        help="Add a second-pass LLM call that reviews and may revise scores.")
    parser.add_argument(
        "--bias-audit",
        action="store_true",
        help=(
            "Re-score every candidate with demographic signals swapped "
            "(name, graduation year) and report score drift. "
            "Adds one LLM call per swap variant per resume."
        ),
    )
    parser.add_argument(
        "--top-bias-audit",
        action="store_true",
        help=(
            f"Re-score the top {TOP_BIAS_AUDIT_N} candidates using 4 name-only variants "
            f"(gender × ethnicity) and classify drift as no / small / large difference. "
            f"Adds {TOP_BIAS_AUDIT_N * 5} LLM calls total after ranking."
        ),
    )
    parser.add_argument(
        "--deep-dive",
        action="store_true",
        help=(
            f"After scoring, write a hiring-manager briefing for the top {TOP_N_DEEP_DIVE} "
            f"candidates. Adds up to {TOP_N_DEEP_DIVE} LLM calls total."
        ),
    )
    args = parser.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set.")
        return 1
    if not os.path.isfile(args.jd):
        print(f"JD file not found: {args.jd}")
        return 1
    if not os.path.isdir(args.resumes):
        print(f"Resumes directory not found: {args.resumes}")
        return 1

    return run(
        args.jd,
        args.resumes,
        args.output,
        args.model,
        args.self_critique,
        args.bias_audit,
        args.top_bias_audit,
        args.deep_dive,
    )


if __name__ == "__main__":
    sys.exit(main())
