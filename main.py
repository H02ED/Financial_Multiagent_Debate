"""
main.py
- Thin CLI entry point for the Multi-Agent Investment Intelligence System.
- All graph wiring lives in graph.py; state initialisation in state.py.

Run:
    python main.py --stock 2330 --query "Should I buy TSMC right now?"
    python main.py --stock 2454 --rounds 3 --persist   # SQLite checkpointer
    python main.py --stock 2330 --auto-hitl            # skip terminal prompt
"""

import argparse
from dotenv import load_dotenv
load_dotenv()  # loads .env before any submodule initialises ChatGroq

from graph import get_compiled_graph
from state import initial_state

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(
    stock_id:       str,
    query:          str,
    max_rounds:     int  = 2,
    persist:        bool = False,
    thread_id:      str  = None,
):
    print("\n" + "=" * 70)
    print("  Multi-Agent Investment Intelligence System")
    print(f"  Stock : {stock_id}  |  Max debate rounds : {max_rounds}")
    print(f"  Persist : {persist}")
    print("=" * 70)

    app = get_compiled_graph(persist=persist)

    state  = initial_state(stock_id, query, max_debate_rounds=max_rounds)
    tid    = thread_id or f"{stock_id}-{query[:20].replace(' ', '_')}"
    config = {"configurable": {"thread_id": tid}}

    # ── Phase 1: run until the HITL interrupt ─────────────────────────────
    print("\n[main] Starting pipeline...\n")
    for step in app.stream(state, config=config, stream_mode="updates"):
        node_name = list(step.keys())[0]
        print(f"  ✓ [{node_name}] completed")

    # ── Phase 2: HITL breakpoint ──────────────────────────────────────────
    # When interrupt_before=["hitl"] is set in graph.py, the graph pauses
    # before hitl executes. We resume by calling stream() again on the
    # SAME thread_id — LangGraph replays from the checkpoint.
    #
    # In terminal mode (no external API), hitl_node handles input() itself,
    # so we just resume with an empty update to let it run.

    print("\n[main] Resuming for HITL review...")
    for step in app.stream(None, config=config, stream_mode="updates"):
        node_name = list(step.keys())[0]
        print(f"  ✓ [{node_name}] completed")

    print("\n" + "=" * 70)
    print("  Pipeline complete.")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Agent Investment Intelligence System"
    )
    parser.add_argument(
        "--stock",
        type=str,
        default="2330",
        help="Taiwan stock ticker (e.g. 2330 = TSMC, 2454 = MediaTek)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Should I invest in this stock right now?",
        help="Natural language investment question",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Max Analyst <-> Red Teamer debate rounds (default: 2)",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Use SQLite checkpointer for session persistence",
    )
    parser.add_argument(
        "--thread",
        type=str,
        default=None,
        help="Custom thread ID (useful for resuming a saved session)",
    )
    args = parser.parse_args()

    run(
        stock_id   = args.stock,
        query      = args.query,
        max_rounds = args.rounds,
        persist    = args.persist,
        thread_id  = args.thread,
    )