"""
analyst.py
----------
Core decision-maker. Reads research_data and a pre-computed signal scorecard,
then produces a structured investment report with BUY / SELL / HOLD.

Key anti-bias measures:
  - Neutral prompt structure (no "Bullish Case" first framing)
  - Hard signal scorecard shown before LLM reasons (anchors to data not vibes)
  - Explicit instruction: recommendation must be derivable from the score
  - If Red Teamer proposes a different recommendation, Analyst must either
    adopt it with justification or refute it point-by-point with data
"""

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import AgentState

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)  # low temp = less hallucination

# ---------------------------------------------------------------------------
# Signal scorecard — computed from raw data BEFORE the LLM sees it
# This anchors the LLM to actual numbers instead of letting it reason freely
# ---------------------------------------------------------------------------

def _compute_scorecard(data: dict) -> tuple[dict, int]:
    """
    Score each signal as +1 (bullish), -1 (bearish), or 0 (neutral/missing).
    Returns (signal_dict, total_score).
    Total > +2  → lean BUY
    Total < -2  → lean SELL
    Between     → HOLD
    """
    signals = {}

    price = data.get("price", {})
    fin   = data.get("financials", {})
    val   = data.get("valuation", {})
    rev   = data.get("revenue", {})
    inst  = data.get("institutional_flow", {})
    marg  = data.get("margin_balance", {})
    bs    = data.get("balance_sheet", {})
    macro = data.get("macro", {})

    # ── Price momentum ────────────────────────────────────────────────────
    above_ma60 = price.get("above_ma60")
    if above_ma60 is True:
        signals["price_above_ma60"] = (+1, "Price above MA60 — uptrend confirmed")
    elif above_ma60 is False:
        signals["price_above_ma60"] = (-1, "Price below MA60 — downtrend confirmed")
    else:
        signals["price_above_ma60"] = (0, "MA60 data unavailable")

    change_3m = price.get("price_change_pct_3m")
    if change_3m is not None:
        if change_3m > 15:
            signals["price_momentum_3m"] = (+1, f"3m gain +{change_3m:.1f}% — strong momentum")
        elif change_3m < -15:
            signals["price_momentum_3m"] = (-1, f"3m loss {change_3m:.1f}% — weak momentum")
        else:
            signals["price_momentum_3m"] = (0, f"3m change {change_3m:.1f}% — neutral")

    # ── Earnings / profitability ───────────────────────────────────────────
    eps = fin.get("eps")
    if eps is not None:
        if eps > 0:
            signals["eps"] = (+1, f"EPS positive: {eps}")
        else:
            signals["eps"] = (-1, f"EPS negative: {eps} — losing money")
    else:
        signals["eps"] = (0, "EPS unavailable")

    gross_margin = fin.get("gross_margin")
    if gross_margin is not None:
        if gross_margin > 30:
            signals["gross_margin"] = (+1, f"Gross margin {gross_margin:.1f}% — healthy")
        elif gross_margin < 10:
            signals["gross_margin"] = (-1, f"Gross margin {gross_margin:.1f}% — very thin")
        else:
            signals["gross_margin"] = (0, f"Gross margin {gross_margin:.1f}% — acceptable")
    else:
        signals["gross_margin"] = (0, "Gross margin unavailable")

    # ── Revenue trend ─────────────────────────────────────────────────────
    yoy = rev.get("revenue_yoy_growth")
    if yoy is not None:
        if yoy > 10:
            signals["revenue_yoy"] = (+1, f"Revenue YoY +{yoy:.1f}% — growing")
        elif yoy < -10:
            signals["revenue_yoy"] = (-1, f"Revenue YoY {yoy:.1f}% — declining")
        else:
            signals["revenue_yoy"] = (0, f"Revenue YoY {yoy:.1f}% — flat")
    else:
        signals["revenue_yoy"] = (0, "Revenue YoY unavailable")

    # ── Valuation ─────────────────────────────────────────────────────────
    pe = val.get("pe_ratio")
    if pe is not None:
        if pe < 0:
            signals["valuation"] = (-1, f"P/E negative ({pe}) — company losing money")
        elif pe < 15:
            signals["valuation"] = (+1, f"P/E {pe:.1f} — potentially undervalued")
        elif pe > 40:
            signals["valuation"] = (-1, f"P/E {pe:.1f} — expensive, priced for perfection")
        else:
            signals["valuation"] = (0, f"P/E {pe:.1f} — fair value range")
    else:
        signals["valuation"] = (0, "P/E unavailable")

    # ── Institutional flow ────────────────────────────────────────────────
    foreign_net = inst.get("foreign_net")
    if foreign_net is not None:
        if foreign_net > 0:
            signals["institutional_flow"] = (+1, f"Foreign investors net buying: +{foreign_net:,.0f}")
        else:
            signals["institutional_flow"] = (-1, f"Foreign investors net SELLING: {foreign_net:,.0f} ← bearish")
    else:
        signals["institutional_flow"] = (0, "Institutional flow unavailable")

    # ── Retail crowding (contrarian) ──────────────────────────────────────
    crowding = marg.get("crowding_signal")
    if crowding == "HIGH":
        signals["retail_crowding"] = (-1, "Retail margin balance HIGH — contrarian sell signal")
    elif crowding == "LOW":
        signals["retail_crowding"] = (+1, "Retail margin balance LOW — not crowded")
    else:
        signals["retail_crowding"] = (0, f"Retail crowding: {crowding or 'unavailable'}")

    # ── Balance sheet ─────────────────────────────────────────────────────
    de = bs.get("de_ratio")
    if de is not None:
        if de > 2.0:
            signals["debt_ratio"] = (-1, f"D/E ratio {de:.2f} — highly leveraged")
        elif de < 0.5:
            signals["debt_ratio"] = (+1, f"D/E ratio {de:.2f} — low debt")
        else:
            signals["debt_ratio"] = (0, f"D/E ratio {de:.2f} — manageable")
    else:
        signals["debt_ratio"] = (0, "D/E ratio unavailable")

    # ── Macro sentiment ───────────────────────────────────────────────────
    fg_score = macro.get("score")
    if fg_score is not None:
        if fg_score > 75:
            signals["macro_sentiment"] = (-1, f"Fear & Greed {fg_score} = EXTREME GREED — contrarian bearish")
        elif fg_score < 25:
            signals["macro_sentiment"] = (+1, f"Fear & Greed {fg_score} = EXTREME FEAR — contrarian bullish")
        else:
            signals["macro_sentiment"] = (0, f"Fear & Greed {fg_score} — neutral macro")
    else:
        signals["macro_sentiment"] = (0, "Macro sentiment unavailable")

    total = sum(v for v, _ in signals.values())
    return signals, total


def _scorecard_text(signals: dict, total: int) -> str:
    lines = ["=== SIGNAL SCORECARD (computed from raw data) ==="]
    for name, (score, desc) in signals.items():
        icon = "▲" if score > 0 else "▼" if score < 0 else "●"
        lines.append(f"  {icon} [{score:+d}] {name:25s} {desc}")
    lines.append(f"\n  TOTAL SCORE: {total:+d}")
    if total > 2:
        lines.append("  SIGNAL LEANS: BUY")
    elif total < -2:
        lines.append("  SIGNAL LEANS: SELL")
    else:
        lines.append("  SIGNAL LEANS: HOLD")
    lines.append("=" * 50)
    return "\n".join(lines)


def _format_research(data: dict) -> str:
    price  = data.get("price", {})
    fin    = data.get("financials", {})
    val    = data.get("valuation", {})
    rev    = data.get("revenue", {})
    inst   = data.get("institutional_flow", {})
    margin = data.get("margin_balance", {})
    bs     = data.get("balance_sheet", {})
    macro  = data.get("macro", {})
    return f"""
=== RAW MARKET DATA (fetched: {data.get('fetched_at', '?')}) ===
Stock: {data.get('stock_id')}

[PRICE]
Close: {price.get('latest_close')} ({price.get('latest_date')})
MA20 : {price.get('ma20')}  |  MA60: {price.get('ma60')}
Above MA60: {price.get('above_ma60')}  |  3m change: {price.get('price_change_pct_3m')}%

[FUNDAMENTALS]
EPS: {fin.get('eps')}  |  Gross margin: {fin.get('gross_margin')}%  |  Net margin: {fin.get('net_margin')}%

[VALUATION]
P/E: {val.get('pe_ratio')}  |  P/B: {val.get('pb_ratio')}  |  Dividend yield: {val.get('dividend_yield')}%

[REVENUE]
Latest: {rev.get('latest_revenue')} ({rev.get('revenue_date')})
YoY growth: {rev.get('revenue_yoy_growth')}%  |  MoM: {rev.get('revenue_mom_growth_pct')}%

[INSTITUTIONAL FLOW — 30d net]
Foreign: {inst.get('foreign_net')}  |  Trust: {inst.get('trust_net')}  |  Dealer: {inst.get('dealer_net')}
Sentiment: {inst.get('net_sentiment')}

[RETAIL RISK]
Margin balance: {margin.get('margin_balance')}  |  Short balance: {margin.get('short_balance')}
Crowding signal: {margin.get('crowding_signal')}

[BALANCE SHEET]
Assets: {bs.get('total_assets')}  |  Liabilities: {bs.get('total_liabilities')}
D/E ratio: {bs.get('de_ratio')}  |  CapEx: {bs.get('capex')}

[MACRO]
Fear & Greed: {macro.get('score')} ({macro.get('signal')})

{data.get('coverage_note', '')}
"""


def _extract_recommendation(report: str) -> str:
    for line in report.upper().splitlines():
        if "FINAL RECOMMENDATION" in line or "STATE:" in line:
            for sig in ("SELL", "BUY", "HOLD"):  # SELL checked first — avoids "BUY" inside "SELL"
                if sig in line:
                    return sig
    # fallback scan — SELL before BUY to avoid false positives
    upper = report.upper()
    for sig in ("SELL", "BUY", "HOLD"):
        if sig in upper:
            return sig
    return ""

# ---------------------------------------------------------------------------
# System prompt — neutral framing, data-anchored
# ---------------------------------------------------------------------------

ANALYST_SYSTEM_PROMPT = """You are a senior equity analyst at a rigorous investment committee.
Your job is to produce an ACCURATE recommendation — BUY, SELL, or HOLD — based entirely
on the data provided. You have NO bias toward any direction.

CRITICAL RULES:
1. Start by reading the SIGNAL SCORECARD. Your recommendation MUST align with the total score
   unless you can cite a specific data point that overrides it.
2. Negative institutional flow (foreign net selling) is a STRONG bearish signal. Do not
   dismiss it without a compelling counter-argument from the data.
3. Negative EPS or gross margin below 10% is a STRONG bearish signal.
4. Do not write "data is unavailable therefore we assume positive" — missing data is a RISK,
   not a neutral factor.
5. If the score leans SELL, your default is SELL unless bullish signals clearly dominate.

Report structure (use these exact headers):

## Signal Scorecard Summary
Restate the total score and what it implies.

## Evidence For (Bulls)
Only signals scoring +1. Be concise.

## Evidence Against (Bears)
Only signals scoring -1. Be concise. Do NOT downplay these.

## Key Uncertainties
Missing data and what risks they represent.

## Final Recommendation
State: BUY | SELL | HOLD
Confidence: High / Medium / Low
Time horizon: Short-term (< 3 months) / Long-term (> 1 year)
Score basis: [restate the numeric total]

If revising after Red Teamer critique:
## Revision Notes
State exactly which critique points you accept and which you reject (with data reason).
If the Red Teamer proposed a different recommendation, you MUST either adopt it
or explicitly refute each of their counter-arguments with data.
"""

# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------

def analyst_node(state: AgentState) -> AgentState:
    research_data   = state.get("research_data", {})
    critique        = state.get("red_team_critique", "")
    debate_round    = state.get("debate_round", 0)
    previous_report = state.get("analyst_report", "")

    print(f"\n[Analyst] Generating report (debate round {debate_round})...")

    # Compute scorecard before sending to LLM
    signals, total = _compute_scorecard(research_data)
    scorecard_block = _scorecard_text(signals, total)
    research_block  = _format_research(research_data)

    print(f"[Analyst] Signal score: {total:+d} → leans {'BUY' if total > 2 else 'SELL' if total < -2 else 'HOLD'}")

    if critique and previous_report:
        user_content = f"""
{scorecard_block}

{research_block}

Your previous report:
{previous_report}

Red Teamer critique:
{critique}

Revise your report. Address every critique point explicitly.
If the Red Teamer proposed a different recommendation, adopt it or refute it with data.
"""
    else:
        user_content = f"""
{scorecard_block}

{research_block}

Produce your investment report. Your recommendation MUST be consistent with the
signal scorecard total score shown above.
"""

    messages = [
        SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response   = llm.invoke(messages)
    new_report = response.content
    rec        = _extract_recommendation(new_report)

    # Sanity check: if score strongly leans one way but LLM went the other, warn
    expected = "BUY" if total > 2 else "SELL" if total < -2 else "HOLD"
    if rec and rec != expected and abs(total) > 3:
        print(f"[Analyst] ⚠ Score={total:+d} suggests {expected} but LLM said {rec}. "
              "Red Teamer will challenge this.")

    print(f"[Analyst] Recommendation: {rec}  (score={total:+d})")

    new_message = AIMessage(content=new_report, name="analyst")
    return {
        **state,
        "analyst_report":  new_report,
        "recommendation":  rec,
        "signal_score":    total,
        "debate_round":    debate_round,
        "messages":        [new_message],
    }
