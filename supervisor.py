"""
supervisor.py
-------------
Orchestrator. Routes between agents based on current state.

Routing logic (deterministic — no LLM call needed):
  1. research_data empty OR (critical data missing AND retry budget left)
       → researcher
  2. analyst_report empty
       → analyst
  3. debate not resolved AND rounds remaining
       → red_teamer (if critique exists) OR analyst (first pass)
  4. debate resolved OR rounds exhausted
       → verification
  5. verification passed
       → hitl

Using deterministic routing instead of an LLM call removes one source of
hallucination and makes the flow predictable and testable.
"""

from state import AgentState

MAX_RESEARCH_RETRIES = 2


def supervisor_node(state: AgentState) -> AgentState:
    research_data   = state.get("research_data", {})
    analyst_report  = state.get("analyst_report", "")
    red_critique    = state.get("red_team_critique", "")
    debate_resolved = state.get("debate_resolved", False)
    debate_round    = state.get("debate_round", 0)
    max_rounds      = state.get("max_debate_rounds", 2)
    data_complete   = state.get("data_complete", False)
    retry_count     = state.get("research_retry_count", 0)
    verif_passed    = state.get("verification_passed", False)
    verif_notes     = state.get("verification_notes", "")

    next_node = _decide(
        research_data, analyst_report, red_critique,
        debate_resolved, debate_round, max_rounds,
        data_complete, retry_count, verif_passed, verif_notes,
    )

    print(f"\n[Supervisor] → {next_node}  "
          f"(round={debate_round}, score={state.get('signal_score', 0):+d}, "
          f"rec={state.get('recommendation', '-')}, "
          f"retry={retry_count})")

    return {**state, "next": next_node}


def _decide(
    research_data, analyst_report, red_critique,
    debate_resolved, debate_round, max_rounds,
    data_complete, retry_count, verif_passed, verif_notes,
) -> str:

    # ── Step 1: Need research? ────────────────────────────────────────────
    if not research_data:
        return "researcher"

    # Retry researcher if critical data is missing and budget allows
    if not data_complete and retry_count < MAX_RESEARCH_RETRIES:
        print(f"[Supervisor] Critical data missing, retrying researcher "
              f"({retry_count}/{MAX_RESEARCH_RETRIES})")
        return "researcher"

    # ── Step 2: Need initial analysis? ───────────────────────────────────
    if not analyst_report:
        return "analyst"

    # ── Step 3: Debate loop ───────────────────────────────────────────────
    if not debate_resolved and debate_round < max_rounds:
        if not red_critique:
            # First critique hasn't happened yet — send to red teamer
            return "red_teamer"
        else:
            # Red teamer has critiqued — analyst must revise
            return "analyst"

    # ── Step 4: Debate done (resolved or max rounds hit) ─────────────────
    if debate_resolved or debate_round >= max_rounds:
        if not verif_notes:
            return "verification"
        # Verification already ran — check if it sent us back to analyst
        if "routing to: analyst" in verif_notes.lower():
            return "analyst"
        return "hitl"

    return "verification"
