"""
hitl.py
- Human-in-the-Loop (HITL) Node — the final checkpoint before report delivery.
- Implements a LangGraph interrupt-based breakpoint so a human can:
  [A] APPROVE   — finalise the report as-is
  [R] REJECT    — discard and restart the analyst from scratch
  [F] FOLLOW-UP — ask a clarifying question; Analyst answers and re-submits
- How LangGraph interrupts work:
  The graph pauses at this node. The human reviews the state, updates
  hitl_decision and hitl_feedback via the LangGraph API or CLI, then
  resumes the graph. The node then routes accordingly.
- For local/CLI use, this file includes an interactive terminal fallback
that prompts the user directly when no interrupt mechanism is wired.
"""

import textwrap
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

try:
    from langgraph.types import interrupt   # LangGraph >= 0.2 interrupt primitive
    HAS_INTERRUPT = True
except ImportError:
    HAS_INTERRUPT = False

from state import AgentState

# ---------------------------------------------------------------------------
# Model (used only for FOLLOW_UP answer generation)
# ---------------------------------------------------------------------------

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)

FOLLOW_UP_SYSTEM_PROMPT = """You are the primary analyst. A human reviewer has asked a
follow-up question about your investment report. Answer concisely and factually,
referring only to data already present in the report. Do not change your recommendation
unless the question reveals a genuine error. Keep your answer under 200 words."""

# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

SEPARATOR = "═" * 70

def _print_report(state: AgentState) -> None:
    """Pretty-print the analyst report and verification status to the terminal."""
    print(f"\n{SEPARATOR}")
    print("  INVESTMENT COMMITTEE — HUMAN REVIEW REQUIRED")
    print(SEPARATOR)
    print(f"  Stock     : {state.get('stock_id')}  |  Query: {state.get('user_query')}")
    print(f"  Recommendation : {state.get('recommendation', 'N/A')}")
    print(f"  Debate rounds  : {state.get('debate_round', 0)}")
    v_passed = state.get("verification_passed", False)
    v_errors = state.get("verification_errors", [])
    print(f"  Verification   : {'✓ PASSED' if v_passed else '⚠ WARNINGS'}")
    if v_errors:
        for e in v_errors:
            print(f"                   • {e}")
    print(SEPARATOR)

    report = state.get("analyst_report", "No report generated.")
    # Wrap long lines for terminal readability
    for line in report.splitlines():
        if len(line) > 100:
            print(textwrap.fill(line, width=100))
        else:
            print(line)

    print(f"\n{SEPARATOR}")


def _print_menu() -> None:
    print("\n  What would you like to do?")
    print("  [A] APPROVE    — accept the report and deliver it")
    print("  [R] REJECT     — discard and restart analysis")
    print("  [F] FOLLOW-UP  — ask the analyst a clarifying question")
    print()


# ---------------------------------------------------------------------------
# Handle FOLLOW_UP: ask Claude to answer the human's question
# ---------------------------------------------------------------------------

def _handle_follow_up(state: AgentState, question: str) -> AgentState:
    """Generate an analyst answer to the human's follow-up question."""
    print(f"\n[HITL] Sending follow-up to Analyst: {question}")

    messages = [
        SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Original report:\n{state.get('analyst_report', '')}\n\n"
                f"Human reviewer question: {question}"
            )
        ),
    ]
    response = llm.invoke(messages)
    answer   = response.content

    print(f"\n[Analyst Answer]\n{answer}\n")

    # After answering, re-present the decision menu
    return answer


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------

def hitl_node(state: AgentState) -> AgentState:
    """
    Pause for human review. Supports three modes:
      1. LangGraph interrupt  — graph pauses; external system writes hitl_decision
      2. Terminal interactive — prompts the reviewer directly (local dev / demo)
      3. Auto-approve         — if hitl_decision was already set upstream
    """

    # ── Display the report ────────────────────────────────────────────────
    _print_report(state)

    # ── Mode 1: LangGraph interrupt (production / API usage) ─────────────
    if HAS_INTERRUPT:
        print("[HITL] Pausing graph for human review via LangGraph interrupt...")
        human_input = interrupt({
            "prompt":         "Review the investment report above.",
            "options":        ["APPROVE", "REJECT", "FOLLOW_UP"],
            "analyst_report": state.get("analyst_report"),
            "recommendation": state.get("recommendation"),
            "stock_id":       state.get("stock_id"),
        })

        decision = str(human_input.get("decision", "APPROVED")).upper()
        feedback = str(human_input.get("feedback", ""))

    # ── Mode 2: Terminal interactive (local dev / demo) ───────────────────
    else:
        decision = ""
        feedback = ""
        follow_up_answer = ""

        while decision not in ("A", "R", "F", "APPROVED", "REJECTED", "FOLLOW_UP"):
            _print_menu()
            raw = input("  Your choice: ").strip().upper()

            if raw in ("F", "FOLLOW_UP"):
                question        = input("  Enter your question: ").strip()
                follow_up_answer = _handle_follow_up(state, question)
                # Re-show report + menu after answering
                _print_report(state)
                if follow_up_answer:
                    print(f"[Analyst answered above] Continue reviewing...\n")
            elif raw in ("A", "APPROVED"):
                decision = "APPROVED"
                feedback = input("  Optional feedback (press Enter to skip): ").strip()
            elif raw in ("R", "REJECTED"):
                decision = "REJECTED"
                feedback = input("  Reason for rejection: ").strip()
            else:
                print("  Please enter A, R, or F.")

    # ── Normalise decision strings ─────────────────────────────────────────
    decision_map = {
        "A": "APPROVED", "APPROVE":  "APPROVED",
        "R": "REJECTED",  "REJECT":   "REJECTED",
        "F": "FOLLOW_UP", "FOLLOWUP": "FOLLOW_UP",
    }
    normalised = decision_map.get(decision, decision)
    if normalised not in ("APPROVED", "REJECTED", "FOLLOW_UP"):
        print(f"[HITL] Unrecognised decision '{decision}' — defaulting to APPROVED.")
        normalised = "APPROVED"

    # ── Act on decision ───────────────────────────────────────────────────
    print(f"\n[HITL] Decision: {normalised}")

    if normalised == "APPROVED":
        final_report = (
            f"# Investment Report — APPROVED BY HUMAN REVIEWER\n"
            f"Stock: {state.get('stock_id')}  |  Recommendation: {state.get('recommendation')}\n"
            f"Reviewer feedback: {feedback or 'None'}\n\n"
            f"{state.get('analyst_report', '')}"
        )
        print("\n[HITL] Report approved. Delivering final output.")
        print(f"\n{SEPARATOR}")
        print(final_report)
        print(SEPARATOR)

    elif normalised == "REJECTED":
        final_report = ""
        print(f"\n[HITL] Report rejected. Reason: {feedback}")
        print("[HITL] Flagging for full restart. (Re-run main.py to restart the pipeline.)")

    else:  # FOLLOW_UP — shouldn't reach here in interrupt mode, handled above
        final_report = state.get("analyst_report", "")
        print("[HITL] Follow-up recorded. Treating as APPROVED after Q&A.")
        normalised = "APPROVED"

    new_message = AIMessage(
        content=f"[HITL] Decision: {normalised}. Feedback: {feedback}",
        name="hitl",
    )

    return {
        **state,
        "hitl_decision": normalised,
        "hitl_feedback": feedback,
        "final_report":  final_report,
        "messages":      [new_message],
    }
