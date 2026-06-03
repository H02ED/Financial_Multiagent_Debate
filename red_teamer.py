"""
red_teamer.py
-------------
The anti-groupthink engine.

Key improvements over v1:
  - Receives the signal scorecard and explicitly checks if Analyst's
    recommendation matches the score
  - If score says SELL but Analyst said BUY, Red Teamer MUST propose SELL
    and demand the Analyst justify the deviation
  - Does NOT force CONSENSUS REACHED on final round — instead forces a
    counter-recommendation if the data warrants it
  - Temperature lowered: adversarial precision > creative rambling
"""

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import AgentState

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

RED_TEAMER_SYSTEM_PROMPT = """You are the Red Teamer (Devil's Advocate) on a professional investment committee.

Your role is to challenge the Analyst's recommendation with data — not opinion.

STEP 1 — CHECK SCORE ALIGNMENT:
The signal scorecard has already been computed from raw data. Read it first.
- If the Analyst's recommendation CONTRADICTS the score, that is your primary attack.
  Example: score = -4 (leans SELL) but Analyst says BUY → you MUST counter-propose SELL.
- State your counter-recommendation explicitly:
  "COUNTER-RECOMMENDATION: SELL" or "COUNTER-RECOMMENDATION: HOLD"

STEP 2 — ATTACK THESE VECTORS:
1. SCORE CONTRADICTION  — Does the recommendation match the total score? If not, challenge it.
2. BEARISH SIGNALS DOWNPLAYED — Did the Analyst dismiss negative institutional flow, negative
   EPS, high D/E, or declining revenue without a strong data-based reason?
3. MISSING DATA AS RISK — Did the Analyst treat missing data as neutral? Missing gross margin,
   revenue data, or balance sheet data represents unknown risk — lean bearish on unknowns.
4. SELECTIVE EVIDENCE — Did the Analyst cherry-pick bullish signals while glossing over bearish ones?
5. MACRO IGNORED — High fear/greed index, rising rates, tariff exposure not addressed?
6. OVERLY OPTIMISTIC LANGUAGE — Words like "strong", "solid", "healthy" without data backing.

OUTPUT FORMAT — use exactly this structure:

## Red Team Critique (Round {round})

### Score vs Recommendation Check
State the score, the Analyst's recommendation, and whether they align.
If misaligned: state COUNTER-RECOMMENDATION: [BUY/SELL/HOLD] and why.

### Critical Flaws (Analyst MUST address these)
2-4 specific data-backed challenges. Cite actual numbers.

### Minor Issues
1-2 secondary concerns.

### Verdict
State EXACTLY one of:
- DEBATE CONTINUES — recommendation must change or be better justified
- CONSENSUS REACHED — recommendation is well-supported by the data

RULES:
- Do NOT say CONSENSUS REACHED if the score and recommendation contradict each other by more than 2 points.
- Do NOT invent risks not present in the data.
- Do NOT be persuaded by confident Analyst language — judge the data, not the prose.
"""


def _debate_resolved(critique: str) -> bool:
    return "CONSENSUS REACHED" in critique.upper()


def red_teamer_node(state: AgentState) -> AgentState:
    analyst_report = state.get("analyst_report", "")
    research_data  = state.get("research_data", {})
    debate_round   = state.get("debate_round", 0)
    max_rounds     = state.get("max_debate_rounds", 2)
    signal_score   = state.get("signal_score", 0)
    recommendation = state.get("recommendation", "")

    new_round = debate_round + 1
    print(f"\n[Red Teamer] Critiquing (round {new_round}/{max_rounds}), "
          f"score={signal_score:+d}, analyst says={recommendation}...")

    # Build full data context so Red Teamer can cite specific numbers
    price  = research_data.get("price", {})
    fin    = research_data.get("financials", {})
    val    = research_data.get("valuation", {})
    rev    = research_data.get("revenue", {})
    inst   = research_data.get("institutional_flow", {})
    marg   = research_data.get("margin_balance", {})
    bs     = research_data.get("balance_sheet", {})
    macro  = research_data.get("macro", {})

    # Compute expected recommendation from score for the Red Teamer to use
    expected = "BUY" if signal_score > 2 else "SELL" if signal_score < -2 else "HOLD"
    score_vs_rec = (
        f"SCORE TOTAL: {signal_score:+d} → data leans {expected}\n"
        f"ANALYST RECOMMENDATION: {recommendation}\n"
        f"ALIGNMENT: {'✓ ALIGNED' if recommendation == expected else '✗ MISALIGNED — analyst must justify deviation'}"
    )

    data_block = f"""
{score_vs_rec}

RAW DATA FOR YOUR REFERENCE:
Price 3m change  : {price.get('price_change_pct_3m')}%
Above MA60       : {price.get('above_ma60')}
EPS              : {fin.get('eps')}
Gross margin     : {fin.get('gross_margin')}%
Net margin       : {fin.get('net_margin')}%
Revenue YoY      : {rev.get('revenue_yoy_growth')}%
P/E ratio        : {val.get('pe_ratio')}
Foreign net (30d): {inst.get('foreign_net')} ({inst.get('net_sentiment')})
Trust net (30d)  : {inst.get('trust_net')}
Retail crowding  : {marg.get('crowding_signal')}
D/E ratio        : {bs.get('de_ratio')}
Fear & Greed     : {macro.get('score')} ({macro.get('signal')})
Missing critical : {research_data.get('missing_critical', [])}
Missing important: {research_data.get('missing_important', [])}
"""

    # On the final round, do NOT force consensus — force a definitive verdict
    if new_round >= max_rounds:
        final_note = (
            "\n\nFINAL ROUND: You must now give a definitive verdict. "
            "If the score and recommendation are misaligned by more than 2 points, "
            "state DEBATE CONTINUES and your counter-recommendation. "
            "Only say CONSENSUS REACHED if the recommendation is genuinely supported."
        )
    else:
        final_note = ""

    user_content = f"""
Analyst Report:
{analyst_report}

{data_block}
Round: {new_round}{final_note}
"""

    system_prompt = RED_TEAMER_SYSTEM_PROMPT.format(round=new_round)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]

    response  = llm.invoke(messages)
    critique  = response.content
    resolved  = _debate_resolved(critique)

    print(f"[Red Teamer] Resolved: {resolved}")
    if not resolved:
        print(f"[Red Teamer] Continuing debate — score={signal_score:+d}, analyst={recommendation}, expected={expected}")

    new_message = AIMessage(content=critique, name="red_teamer")
    return {
        **state,
        "red_team_critique": critique,
        "debate_round":      new_round,
        "debate_resolved":   resolved,
        "messages":          [new_message],
    }
