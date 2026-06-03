"""
app.py
------
Streamlit UI for the Multi-Agent Investment Intelligence System.
Streams each agent's output live as the debate unfolds.

Run:
    streamlit run app.py

Zero changes required to any existing agent file.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from graph import build_graph
from state import initial_state
from langgraph.checkpoint.memory import MemorySaver
from backtest import run_backtest

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Investment Intelligence System",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def init_session():
    defaults = {
        "running":            False,
        "done":               False,
        "awaiting_hitl":      False,
        "thread_id":          None,
        "app":                None,
        "log":                [],
        "final_report":       "",
        "recommendation":     "",
        "debate_round":       0,
        "verification_notes": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ---------------------------------------------------------------------------
# Agent style mapping
# ---------------------------------------------------------------------------

AGENT_STYLE = {
    "supervisor":   ("🧠", "blue"),
    "researcher":   ("🔍", "green"),
    "analyst":      ("📊", "blue"),
    "red_teamer":   ("🔴", "red"),
    "verification": ("✅", "green"),
    "hitl":         ("👤", "violet"),
}

# ---------------------------------------------------------------------------
# Build graph — cached per session
# ---------------------------------------------------------------------------

@st.cache_resource
def get_graph():
    return build_graph(checkpointer=MemorySaver())

# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")
    stock_id   = st.text_input("Taiwan stock ticker", value="2330",
                               help="2330=TSMC  2454=MediaTek  2317=Foxconn")
    query      = st.text_area("Your question",
                              value="Should I invest in this stock right now?",
                              height=80)
    max_rounds = st.slider("Max debate rounds", 1, 4, 2)
    st.divider()
    run_btn   = st.button("▶  Run analysis", use_container_width=True,
                          disabled=st.session_state.running, type="primary")
    reset_btn = st.button("↺  Reset", use_container_width=True,
                          disabled=st.session_state.running)
    st.divider()
    st.markdown("**Agent legend**")
    for name, (icon, _) in AGENT_STYLE.items():
        st.caption(f"{icon}  {name.replace('_',' ').title()}")

# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

if reset_btn:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("📈 Multi-Agent Investment Intelligence")
st.caption("Groq · LangGraph · FinMind API · Anti-groupthink debate loop")

tab_analysis, tab_backtest = st.tabs(["🤖 Live Analysis", "📊 Backtest"])

with tab_analysis:
    col_live, col_report = st.columns([3, 2], gap="large")
    with col_live:
        st.subheader("Live debate feed")
        feed_area = st.container(height=580, border=True)
    with col_report:
        st.subheader("Output")
        report_area = st.empty()

with tab_backtest:

    st.subheader("Signal Backtest")
    st.caption(
        "Replays the scorecard month-by-month through history using the same logic "
        "as the live system. Measures if BUY/SELL/HOLD signals predicted actual forward returns."
    )

    bt_col1, bt_col2 = st.columns([1, 1], gap="large")

    with bt_col1:
        bt_stock   = st.text_input("Stock ticker(s)", value="2330 2498",
                                   help="Space-separated tickers  e.g. 2330 2454 2498",
                                   key="bt_stock")
        bt_years   = st.slider("Years of history", 0.5, 3.0, 1.5, 0.5, key="bt_years")
        bt_step    = st.selectbox("Evaluation frequency", [15, 30, 45, 60], index=1, key="bt_step")
        bt_horizons = st.multiselect("Forward return horizons (days)",
                                     [15, 30, 60, 90], default=[30, 60, 90], key="bt_horizons")

    with bt_col2:
        st.markdown("**What this measures**")
        st.markdown(
            "- **Signal accuracy** — % of BUY/SELL/HOLD calls that matched the stock's actual move\n"
            "- **Win rate** — % of signals where the forward return was positive\n"
            "- **Avg return** — mean forward return after each signal\n"
            "- **vs Buy-and-hold** — how our signals compare to simply holding the stock\n\n"
            "> ⚠️ Past signal performance does not guarantee future results. "
            "This is for research and demonstration purposes only."
        )

    run_bt_btn = st.button("▶  Run Backtest", type="primary", key="run_bt",
                           disabled=st.session_state.get("bt_running", False))

    if "bt_results" not in st.session_state:
        st.session_state["bt_results"] = {}

    if run_bt_btn:
        tickers = [t.strip() for t in bt_stock.split() if t.strip()]
        horizons = sorted(bt_horizons) if bt_horizons else [30, 60, 90]

        st.session_state["bt_running"] = True
        st.session_state["bt_results"] = {}

        progress = st.progress(0, text="Starting backtest...")
        all_results = {}

        for i, ticker in enumerate(tickers):
            progress.progress((i) / len(tickers), text=f"Running {ticker}...")
            with st.spinner(f"Fetching historical data for {ticker}..."):
                bt = run_backtest(
                    stock_id  = ticker,
                    years     = bt_years,
                    horizons  = horizons,
                    step_days = bt_step,
                )
            if bt:
                all_results[ticker] = bt

        progress.progress(1.0, text="Done!")
        st.session_state["bt_results"] = all_results
        st.session_state["bt_running"] = False
        st.rerun()

    # ── Render saved results ───────────────────────────────────────────────
    bt_results = st.session_state.get("bt_results", {})
    if bt_results:
        import pandas as pd

        # ── Summary table across all stocks ───────────────────────────────
        if len(bt_results) > 1:
            st.markdown("### Summary")
            summary_rows = []
            for ticker, bt in bt_results.items():
                stats = bt.get("stats", {})
                row   = {
                    "Stock":    ticker,
                    "Period":   f"{bt['backtest_start']} → {bt['backtest_end']}",
                    "Signals":  stats.get("total_signals", 0),
                    "Accuracy": f"{stats.get('overall_accuracy', '?')}%",
                    "BH Return": f"{bt.get('bh_return_pct', '?')}%",
                }
                for sig in ("BUY", "SELL", "HOLD"):
                    d = stats.get("by_signal", {}).get(sig, {})
                    row[f"{sig} acc"] = f"{d.get('accuracy', 0)}%"
                summary_rows.append(row)
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        # ── Per-stock detail ───────────────────────────────────────────────
        for ticker, bt in bt_results.items():
            st.markdown(f"---\n### {ticker} — Detailed Results")
            stats    = bt.get("stats", {})
            horizons = bt.get("horizons", [30, 60, 90])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total signals",    stats.get("total_signals", 0))
            m2.metric("Overall accuracy", f"{stats.get('overall_accuracy', '?')}%")
            m3.metric("Buy-and-hold",     f"{bt.get('bh_return_pct', '?')}%")
            buy_sig = stats.get("by_signal", {}).get("BUY", {})
            m4.metric("BUY accuracy",     f"{buy_sig.get('accuracy', '?')}%")

            # Signal breakdown
            sig_rows = []
            for sig in ("BUY", "SELL", "HOLD"):
                d = stats.get("by_signal", {}).get(sig, {})
                if d.get("count", 0) > 0:
                    sig_rows.append({
                        "Signal":      sig,
                        "Count":       d["count"],
                        "Accuracy":    f"{d['accuracy']}%",
                        "Avg 30d ret": f"{d.get('avg_ret_30d', '?')}%",
                    })
            if sig_rows:
                st.markdown("**By signal type**")
                st.dataframe(pd.DataFrame(sig_rows), use_container_width=True, hide_index=True)

            # Horizon breakdown
            h_rows = []
            for h in sorted(horizons):
                hd = stats.get("by_horizon", {}).get(h, {})
                if hd:
                    h_rows.append({
                        "Horizon": f"{h}d",
                        "Avg Return":  f"{hd.get('avg_return', '?')}%",
                        "Win Rate":    f"{hd.get('win_rate', '?')}%",
                        "Best":        f"{hd.get('max_return', '?')}%",
                        "Worst":       f"{hd.get('min_return', '?')}%",
                    })
            if h_rows:
                st.markdown("**By forward horizon**")
                st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)

            # Signal timeline chart
            results_rows = bt.get("results", [])
            if results_rows:
                chart_data = pd.DataFrame(results_rows)
                chart_data["date"] = pd.to_datetime(chart_data["date"])
                chart_data = chart_data.set_index("date")

                st.markdown("**Signal score over time**")
                st.line_chart(chart_data[["score"]], height=200)

                if "ret_30d" in chart_data.columns:
                    st.markdown("**30-day forward return after each signal**")
                    st.bar_chart(chart_data[["ret_30d"]].dropna(), height=200)

            # Raw data table
            with st.expander("Raw signal log", expanded=False):
                display_cols = ["date", "signal", "score", "entry_price", "correct", "top_signals"]
                for h in horizons:
                    if f"ret_{h}d" in pd.DataFrame(results_rows).columns:
                        display_cols.append(f"ret_{h}d")
                df_raw = pd.DataFrame(results_rows)[
                    [c for c in display_cols if c in pd.DataFrame(results_rows).columns]
                ]
                # Colour correct column
                def highlight_correct(val):
                    if val is True:   return "background-color: #d4edda"
                    if val is False:  return "background-color: #f8d7da"
                    return ""
                st.dataframe(
                    df_raw.style.applymap(highlight_correct, subset=["correct"]),
                    use_container_width=True,
                )

# ---------------------------------------------------------------------------
# Helper: append one agent step to log + render it
# ---------------------------------------------------------------------------

def _append_and_render(node_name: str, node_state: dict):
    icon, _ = AGENT_STYLE.get(node_name, ("⚙️", "gray"))
    content = ""

    if node_name == "researcher":
        data  = node_state.get("research_data", {})
        price = data.get("price", {})
        fin   = data.get("financials", {})
        val   = data.get("valuation", {})
        macro = data.get("macro", {})
        inst  = data.get("institutional_flow", {})
        content = (
            f"**Stock:** {data.get('stock_id')}  \n"
            f"**Close:** {price.get('latest_close')} ({price.get('latest_date')})  \n"
            f"**Above MA60:** {price.get('above_ma60')}  \n"
            f"**EPS:** {fin.get('eps')}  |  **P/E:** {val.get('pe_ratio')}  \n"
            f"**Fear & Greed:** {macro.get('score')} ({macro.get('signal')})  \n"
            f"**Foreign net (30d):** {inst.get('foreign_net')}"
        )

    elif node_name == "analyst":
        report = node_state.get("analyst_report", "")
        rec    = node_state.get("recommendation", "")
        if rec:
            st.session_state.recommendation = rec
        if report:
            st.session_state.final_report = report
        content = report or "_No report yet._"

    elif node_name == "red_teamer":
        critique = node_state.get("red_team_critique", "")
        resolved = node_state.get("debate_resolved", False)
        rnd      = node_state.get("debate_round", 0)
        st.session_state.debate_round = rnd
        badge = "✅ Resolved" if resolved else "⏳ Continuing"
        content = f"{critique}\n\n---\n**Debate status:** {badge}  |  **Round:** {rnd}"

    elif node_name == "supervisor":
        nxt     = node_state.get("next", "?")
        content = f"Routing → **{nxt}**"

    elif node_name == "verification":
        notes  = node_state.get("verification_notes", "")
        passed = node_state.get("verification_passed", False)
        errors = node_state.get("verification_errors", [])
        st.session_state.verification_notes = notes
        status = "✅ PASS" if passed else "⚠️ WARNINGS"
        issues = ", ".join(errors) if errors else "None"
        content = f"**Result:** {status}  \n**Issues:** {issues}"

    elif node_name == "hitl":
        decision = node_state.get("hitl_decision", "PENDING")
        feedback = node_state.get("hitl_feedback", "")
        final    = node_state.get("final_report", "")
        if final:
            st.session_state.final_report = final
        content = f"**Decision:** {decision}" + (f"  \n**Feedback:** {feedback}" if feedback else "")

    if not content:
        return

    st.session_state.log.append((node_name, content))

    with feed_area:
        collapsed = node_name == "supervisor"
        with st.expander(f"{icon} {node_name.replace('_',' ').title()}", expanded=not collapsed):
            st.markdown(content)


def _render_report():
    with report_area.container():
        rec = st.session_state.recommendation
        if rec:
            color = {"BUY": "green", "SELL": "red", "HOLD": "orange"}.get(rec, "gray")
            st.markdown(f"<h2 style='color:{color}'>{rec}</h2>", unsafe_allow_html=True)
            st.caption(f"Debate rounds: {st.session_state.debate_round}")

        vnotes = st.session_state.verification_notes
        if vnotes:
            with st.expander("Verification notes", expanded=False):
                st.code(vnotes, language=None)

        fr = st.session_state.final_report
        if fr:
            st.divider()
            st.markdown(fr)


def _render_hitl_panel():
    if not st.session_state.awaiting_hitl:
        return
    with col_report:
        st.divider()
        st.subheader("👤 Human review")
        st.info(f"Recommendation: **{st.session_state.recommendation}**\n\nPlease review the report.")
        feedback = st.text_area("Feedback / follow-up question", key="hitl_fb", height=70)
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("✅ Approve", use_container_width=True, type="primary"):
                _resume_hitl("APPROVED", feedback)
        with c2:
            if st.button("❌ Reject", use_container_width=True):
                _resume_hitl("REJECTED", feedback)
        with c3:
            if st.button("💬 Follow-up", use_container_width=True):
                _resume_hitl("FOLLOW_UP", feedback)


def _resume_hitl(decision: str, feedback: str):
    st.session_state.awaiting_hitl = False
    st.session_state.running       = True
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    app    = st.session_state.app
    app.update_state(config,
                     {"hitl_decision": decision, "hitl_feedback": feedback},
                     as_node="hitl")
    for chunk in app.stream(None, config=config, stream_mode="updates"):
        for node_name, node_state in chunk.items():
            _append_and_render(node_name, node_state)
    _render_report()
    st.session_state.running = False
    st.session_state.done    = True
    st.rerun()

# ---------------------------------------------------------------------------
# Replay existing log on rerun
# ---------------------------------------------------------------------------

with feed_area:
    for node_name, content in st.session_state.log:
        icon, _ = AGENT_STYLE.get(node_name, ("⚙️", "gray"))
        collapsed = node_name == "supervisor"
        with st.expander(f"{icon} {node_name.replace('_',' ').title()}", expanded=not collapsed):
            st.markdown(content)

_render_report()
_render_hitl_panel()

# ---------------------------------------------------------------------------
# Main pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline():
    st.session_state.update({
        "running": True, "done": False, "log": [],
        "final_report": "", "recommendation": "",
        "debate_round": 0, "verification_notes": "",
        "awaiting_hitl": False,
    })

    thread_id = f"{stock_id}-{query[:15].replace(' ','_')}"
    st.session_state.thread_id = thread_id

    app    = get_graph()
    st.session_state.app = app
    config = {"configurable": {"thread_id": thread_id}}
    state  = initial_state(stock_id, query, max_debate_rounds=max_rounds)

    with feed_area:
        st.info(f"Starting analysis for **{stock_id}**...")

    for chunk in app.stream(state, config=config, stream_mode="updates"):
        for node_name, node_state in chunk.items():
            _append_and_render(node_name, node_state)
        _render_report()

        snapshot = app.get_state(config)
        if snapshot.next and "hitl" in snapshot.next:
            st.session_state.awaiting_hitl = True
            st.session_state.running       = False
            st.rerun()
            return

    st.session_state.running = False
    st.session_state.done    = True
    st.rerun()

if run_btn and not st.session_state.running:
    run_pipeline()

if st.session_state.done and st.session_state.final_report:
    st.success("✅ Analysis complete — see the final report on the right.")
