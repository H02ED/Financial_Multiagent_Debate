"""
graph.py
- Builds and compiles the LangGraph StateGraph for the Multi-Agent
Investment Intelligence System.
- This module owns:
  - Node registration
  - Edge wiring (linear + conditional)
  - The Analyst ↔ Red Teamer debate loop logic
  - Checkpointer setup (in-memory or SQLite for persistence)
  - HITL interrupt breakpoint
- Supervisor reads state["next"] and routes accordingly.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    HAS_SQLITE = True
except ImportError:
    HAS_SQLITE = False

from state        import AgentState
from supervisor   import supervisor_node
from researcher   import researcher_node
from analyst      import analyst_node
from red_teamer   import red_teamer_node
from verification import verification_node
from hitl         import hitl_node

# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------

def route_from_supervisor(state: AgentState) -> str:
    """
    Reads state["next"] set by the Supervisor and returns the target node name.
    Falls back to "verification" if the value is unrecognised.
    """
    destination = state.get("next", "verification").lower().strip()
    valid = {"researcher", "analyst", "red_teamer", "verification", "hitl"}
    if destination not in valid:
        print(f"[graph] Unknown route '{destination}' — defaulting to verification.")
        return "verification"
    return destination


def route_from_verification(state: AgentState) -> str:
    """
    Verification can either push back to analyst (one retry) or forward to HITL.
    Reads state["next"] which verification_node sets explicitly.
    """
    return state.get("next", "hitl")

# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None) -> StateGraph:
    """
    Construct the StateGraph. Pass a checkpointer for persistence;
    leave None for a stateless (no-resume) run.
    """
    graph = StateGraph(AgentState)

    # ── Register all nodes ────────────────────────────────────────────────
    graph.add_node("supervisor",   supervisor_node)
    graph.add_node("researcher",   researcher_node)
    graph.add_node("analyst",      analyst_node)
    graph.add_node("red_teamer",   red_teamer_node)
    graph.add_node("verification", verification_node)
    graph.add_node("hitl",         hitl_node)

    # ── Entry point ───────────────────────────────────────────────────────
    graph.set_entry_point("supervisor")

    # ── Supervisor: conditional fan-out to any node ───────────────────────
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "researcher":   "researcher",
            "analyst":      "analyst",
            "red_teamer":   "red_teamer",
            "verification": "verification",
            "hitl":         "hitl",
        },
    )

    # ── Worker nodes: all return to supervisor for re-routing ─────────────
    # Exception: verification has its own conditional edge (may retry analyst)
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("analyst",    "supervisor")
    graph.add_edge("red_teamer", "supervisor")

    # ── Verification: either retry analyst or proceed to HITL ─────────────
    graph.add_conditional_edges(
        "verification",
        route_from_verification,
        {
            "analyst": "analyst",   # retry path (max once)
            "hitl":    "hitl",      # normal path
        },
    )

    # ── HITL is the terminal node ─────────────────────────────────────────
    graph.add_edge("hitl", END)

    # ── Compile ───────────────────────────────────────────────────────────
    compiled = graph.compile(
        checkpointer=checkpointer,
        # HITL interrupt: graph pauses before this node when using
        # the LangGraph API / SDK. Remove interrupt_before for auto-mode.
        interrupt_before=["hitl"],
    )

    return compiled


# ---------------------------------------------------------------------------
# Checkpointer factory
# ---------------------------------------------------------------------------

def make_checkpointer(mode: str = "memory", db_path: str = "investment_system.db"):
    """
    Return a checkpointer instance.

    mode="memory"  — fast, no persistence (good for development)
    mode="sqlite"  — persists state to disk; allows session resume
    """
    if mode == "sqlite" and HAS_SQLITE:
        print(f"[graph] Using SQLite checkpointer → {db_path}")
        return SqliteSaver.from_conn_string(db_path)

    if mode == "sqlite" and not HAS_SQLITE:
        print("[graph] WARNING: langgraph-checkpoint-sqlite not installed. "
              "Falling back to MemorySaver. "
              "Install with: pip install langgraph-checkpoint-sqlite")

    print("[graph] Using in-memory checkpointer (no persistence).")
    return MemorySaver()


# ---------------------------------------------------------------------------
# Convenience: compile with defaults
# ---------------------------------------------------------------------------

def get_compiled_graph(persist: bool = False, db_path: str = "investment_system.db"):
    """
    One-liner to get a ready-to-use compiled graph.

    persist=False → MemorySaver (default for dev/demo)
    persist=True  → SqliteSaver (recommended for production)
    """
    checkpointer = make_checkpointer("sqlite" if persist else "memory", db_path)
    return build_graph(checkpointer=checkpointer)
