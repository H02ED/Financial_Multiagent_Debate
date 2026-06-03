"""
state.py
--------
Single source of truth for the shared AgentState TypedDict.
Every node reads from and writes to this schema — import it everywhere.

Field ownership:
  main.py        → initialises all fields
  supervisor.py  → writes next
  researcher.py  → writes research_data
  analyst.py     → writes analyst_report, recommendation
  red_teamer.py  → writes red_team_critique, debate_round, debate_resolved
  verification.py→ writes verification_passed, verification_notes, verification_errors
  hitl.py        → writes hitl_decision, hitl_feedback, final_report
  All nodes      → append to messages
"""

from typing import TypedDict, Annotated, Literal
import operator


class AgentState(TypedDict):

    # ── User input ──────────────────────────────────────────────────────────
    stock_id:   str          # Taiwan stock ticker, e.g. "2330" (TSMC)
    user_query: str          # original natural-language question from user

    # ── Research (Researcher) ───────────────────────────────────────────────
    research_data:    dict   # all raw data from FinMind / TWSE / macro APIs
    data_complete:    bool   # True if check_data_completeness passed
    missing_fields:   list   # list of missing dataset.field strings

    # ── Research retry ──────────────────────────────────────────────────────
    research_retry_count: int  # how many times researcher has run (0 = first time)

    # ── Analysis (Analyst) ──────────────────────────────────────────────────
    analyst_report:   str    # full markdown investment report
    recommendation:   Literal["BUY", "SELL", "HOLD", ""]
    signal_score:     int    # numeric scorecard total computed before LLM runs

    # ── Debate (Red Teamer <-> Analyst loop) ─────────────────────────────────
    red_team_critique:   str   # latest critique from Red Teamer
    debate_round:        int   # incremented each time Red Teamer runs
    max_debate_rounds:   int   # hard cap to prevent infinite loops
    debate_resolved:     bool  # True when Red Teamer says CONSENSUS REACHED

    # ── Verification ────────────────────────────────────────────────────────
    verification_passed: bool  # True if all guardrails cleared
    verification_notes:  str   # human-readable summary of checks performed
    verification_errors: list  # list of failed checks (empty = all passed)

    # ── Human-in-the-Loop ───────────────────────────────────────────────────
    hitl_decision:  Literal["APPROVED", "REJECTED", "FOLLOW_UP", "PENDING", ""]
    hitl_feedback:  str    # free-text feedback from the human reviewer

    # ── Routing ─────────────────────────────────────────────────────────────
    next: str              # name of the next node (set by supervisor / verification)

    # ── Final output ────────────────────────────────────────────────────────
    final_report: str      # approved, human-stamped report ready for delivery

    # ── Conversation log ────────────────────────────────────────────────────
    messages: Annotated[list, operator.add]   # all agent messages; auto-merged


# ---------------------------------------------------------------------------
# Default initial state factory
# ---------------------------------------------------------------------------

def initial_state(stock_id: str, user_query: str, max_debate_rounds: int = 2) -> AgentState:
    """Return a fully-initialised AgentState with safe defaults."""
    return AgentState(
        stock_id             = stock_id,
        user_query           = user_query,
        research_data        = {},
        data_complete        = False,
        missing_fields       = [],
        research_retry_count = 0,
        analyst_report       = "",
        recommendation       = "",
        signal_score         = 0,
        red_team_critique    = "",
        debate_round         = 0,
        max_debate_rounds    = max_debate_rounds,
        debate_resolved      = False,
        verification_passed  = False,
        verification_notes   = "",
        verification_errors  = [],
        hitl_decision        = "PENDING",
        hitl_feedback        = "",
        next                 = "",
        final_report         = "",
        messages             = [],
    )
