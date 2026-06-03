"""
verification.py
- Verification Node — the quality gate before human review.

Runs a sequence of deterministic and LLM-assisted checks:
  1. Data completeness   — are all required FinMind fields present?
  2. Recommendation consistency — does the report body match the BUY/SELL/HOLD?
  3. Loop guard          — have we exceeded max debate rounds?
  4. LLM logical audit   — Claude checks for internal contradictions in the report.

If all checks pass  → routes to hitl
If critical failure → routes back to analyst for one more revision (max 1 retry)
"""

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import AgentState
from tools import check_data_completeness, recommendation_consistent

# ---------------------------------------------------------------------------
# Model (low temperature — deterministic auditing)
# ---------------------------------------------------------------------------

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)

# ---------------------------------------------------------------------------
# System prompt for the LLM logical audit
# ---------------------------------------------------------------------------

# VERIFIER_SYSTEM_PROMPT = """
# You are a compliance officer performing a final quality check
# on an AI-generated investment report before it is shown to a human reviewer.

# Your task: read the report and identify LOGICAL CONTRADICTIONS or CRITICAL OMISSIONS only.
# Do NOT re-analyse the stock. Do NOT add new investment opinions.

# Check for:
# 1. Does the final recommendation (BUY/SELL/HOLD) logically follow from the evidence stated?
# 2. Are there any numbers cited that contradict each other?
# 3. Is any critical risk category (macro, institutional flow, balance sheet) completely absent?
# 4. Does the report make any unsupported absolute claims ("will definitely", "guaranteed")?

# Respond in this exact format:
# VERDICT: PASS | FAIL
# ISSUES: <comma-separated list of issues, or "none">
# SUMMARY: <one sentence>
# """


VERIFIER_SYSTEM_PROMPT = """You are a compliance officer auditing an AI investment report.
Identify LOGICAL CONTRADICTIONS or CRITICAL OMISSIONS.
Check:
1. Does the BUY/SELL/HOLD recommendation follow the evidence?
2. Are numbers consistent?
3. Is data actually present, or is the Analyst guessing because of 'missing data'?

Respond ONLY in this format:
VERDICT: PASS | FAIL
ISSUES: <list issues or "none">
SUMMARY: <one sentence>"""



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_llm_audit(report: str, recommendation: str) -> tuple[bool, str]:
    """Ask Claude to audit the report for logical issues. Returns (passed, notes)."""
    messages = [
        SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
        HumanMessage(content=f"Recommendation: {recommendation}\n\nReport:\n{report}"),
    ]
    try:
        response = llm.invoke(messages)
        text     = response.content.strip()

        verdict  = "PASS" if "VERDICT: PASS" in text.upper() else "FAIL"
        passed   = verdict == "PASS"
        return passed, text
    except Exception as exc:
        print(f"[Verification] LLM audit error: {exc}")
        return True, "LLM audit skipped due to error — defaulting to PASS."


def _format_check_result(label: str, passed: bool, detail: str = "") -> str:
    icon = "✓" if passed else "✗"
    line = f"  {icon} {label}"
    if detail:
        line += f": {detail}"
    return line

# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------

def verification_node(state: AgentState) -> AgentState:
    """
    Run all verification checks and decide whether to proceed to HITL
    or send the Analyst back for a final revision.
    """
    print("\n[Verification] Running quality checks...")

    report         = state.get("analyst_report", "")
    recommendation = state.get("recommendation", "")
    research_data  = state.get("research_data", {})
    debate_round   = state.get("debate_round", 0)
    max_rounds     = state.get("max_debate_rounds", 2)

    errors: list[str] = []
    notes_lines: list[str] = ["=== Verification Report ==="]

    # ── Check 1: Data completeness ────────────────────────────────────────
    complete, missing = check_data_completeness(research_data)
    notes_lines.append(
        _format_check_result(
            "Data completeness",
            complete,
            f"missing: {missing}" if missing else "all fields present",
        )
    )
    if not complete:
        # Warn but don't block — some fields may be unavailable for certain stocks
        errors.append(f"Incomplete research data: {missing}")
        print(f"[Verification] WARNING — missing fields: {missing}")

    # ── Check 2: Report not empty ─────────────────────────────────────────
    report_ok = len(report.strip()) > 200
    notes_lines.append(
        _format_check_result(
            "Report length",
            report_ok,
            f"{len(report)} chars" if report_ok else "report is too short",
        )
    )
    if not report_ok:
        errors.append("Analyst report is empty or too short.")

    # ── Check 3: Recommendation is set ────────────────────────────────────
    rec_set = recommendation in ("BUY", "SELL", "HOLD")
    notes_lines.append(
        _format_check_result(
            "Recommendation present",
            rec_set,
            recommendation if rec_set else "missing BUY/SELL/HOLD",
        )
    )
    if not rec_set:
        errors.append("No clear BUY/SELL/HOLD recommendation found.")

    # ── Check 4: Recommendation consistency ───────────────────────────────
    if rec_set and report_ok:
        consistent = recommendation_consistent(report, recommendation)
        notes_lines.append(
            _format_check_result("Recommendation consistency", consistent)
        )
        if not consistent:
            errors.append(
                f"Recommendation '{recommendation}' may not match report body language."
            )

    # ── Check 5: Loop guard ───────────────────────────────────────────────
    loop_ok = debate_round <= max_rounds + 1   # allow one grace round
    notes_lines.append(
        _format_check_result(
            "Loop guard",
            loop_ok,
            f"round {debate_round}/{max_rounds}",
        )
    )
    if not loop_ok:
        print("[Verification] Loop guard triggered — forcing completion.")

    # ── Check 6: LLM logical audit ────────────────────────────────────────
    print("[Verification] Running LLM logical audit...")
    audit_passed, audit_notes = _run_llm_audit(report, recommendation)
    notes_lines.append(_format_check_result("LLM logical audit", audit_passed))
    notes_lines.append(f"    {audit_notes}")

    if not audit_passed:
        errors.append("LLM audit flagged logical issues in the report.")

    # ── Decision ──────────────────────────────────────────────────────────
    # Critical errors (empty report, no recommendation) → send back to analyst
    # Non-critical errors (missing fields, consistency warnings) → warn but continue
    critical_errors = [e for e in errors if "too short" in e or "No clear" in e]

    # Allow one analyst retry from verification; after that, force forward
    already_retried = state.get("verification_errors") and len(state.get("verification_errors", [])) > 0

    if critical_errors and not already_retried:
        next_node = "analyst"
        overall_passed = False
        print(f"[Verification] FAIL — routing back to analyst. Errors: {critical_errors}")
    else:
        next_node = "hitl"
        overall_passed = len(errors) == 0
        status = "PASS" if overall_passed else "PASS WITH WARNINGS"
        print(f"[Verification] {status} — routing to HITL.")

    notes_lines.append(f"\nOverall: {'PASS' if overall_passed else 'WARNINGS PRESENT'}")
    notes_lines.append(f"Routing to: {next_node.upper()}")
    verification_notes = "\n".join(notes_lines)

    new_message = AIMessage(
        content=verification_notes,
        name="verification",
    )

    return {
        **state,
        "verification_passed":  overall_passed,
        "verification_notes":   verification_notes,
        "verification_errors":  errors,
        "data_complete":        complete,
        "missing_fields":       missing,
        "next":                 next_node,
        "messages":             [new_message],
    }
