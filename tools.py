"""
tools.py
- Centralised API wrappers and utility tools used by the Researcher agent.
All agents import from here — nothing hits the network elsewhere.

APIs:
  - FinMind  : Taiwan stock financial data (requires free API token)
  - TWSE     : Taiwan Stock Exchange open API (no token required)
  - CNN Fear & Greed : macro sentiment proxy (no token required)

Environment variables:
  FINMIND_API_TOKEN  — get one free at https://finmindtrade.com/
"""

import os
import requests
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
TWSE_API_URL    = "https://openapi.twse.com.tw/v1"
FINMIND_TOKEN   = os.environ.get("FINMIND_API_TOKEN", "")

DEFAULT_TIMEOUT = 15  # seconds

# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _finmind_get(dataset: str, stock_id: str, start_date: str) -> list[dict]:
    """
    Generic FinMind dataset fetch.
    Returns list of row dicts, or [] on any failure.
    """
    params = {
        "dataset":    dataset,
        "data_id":    stock_id,
        "start_date": start_date,
        "token":      FINMIND_TOKEN,
    }
    try:
        resp = requests.get(FINMIND_API_URL, params=params, timeout=DEFAULT_TIMEOUT)
        resp.raise_for_status()
        body = resp.json()
        if body.get("status") == 200:
            return body.get("data", [])
        print(f"[tools] FinMind non-200 for {dataset}: {body.get('msg')}")
    except requests.exceptions.Timeout:
        print(f"[tools] Timeout fetching {dataset} for {stock_id}")
    except Exception as exc:
        print(f"[tools] Error fetching {dataset}: {exc}")
    return []


def _twse_get(endpoint: str) -> list[dict]:
    """
    Generic TWSE open-API fetch (no token needed).
    e.g. endpoint = '/exchangeReport/STOCK_DAY?stockNo=2330'
    """
    try:
        resp = requests.get(
            TWSE_API_URL + endpoint,
            timeout=DEFAULT_TIMEOUT,
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[tools] TWSE error ({endpoint}): {exc}")
    return []


def _start(days_back: int) -> str:
    """Return ISO date string N days ago."""
    return (datetime.today() - timedelta(days=days_back)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# ── Price & Momentum ─────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

# def get_price_data(stock_id: str, months: int = 3) -> dict:
def get_price_data(stock_id: str,  months: int = 3, expanded: bool = False) -> dict:
    """
    Daily OHLCV for the past `months` months.
    Computes MA20, MA60, 3-month price change.
    """
    months = 6 if expanded else 3
    rows = _finmind_get("TaiwanStockPrice", stock_id, _start(months * 31))
    if not rows:
        return {}

    closes = [r["close"] for r in rows if r.get("close") is not None]
    latest = rows[-1]

    ma20 = sum(closes[-20:]) / min(len(closes), 20) if closes else None
    ma60 = sum(closes[-60:]) / min(len(closes), 60) if closes else None

    return {
        "latest_close":        latest.get("close"),
        "latest_date":         latest.get("date"),
        "open":                latest.get("open"),
        "high":                latest.get("max"),
        "low":                 latest.get("min"),
        "volume":              latest.get("Trading_Volume"),
        "ma20":                round(ma20, 2) if ma20 else None,
        "ma60":                round(ma60, 2) if ma60 else None,
        "above_ma20":          closes[-1] > ma20 if closes and ma20 else None,
        "above_ma60":          closes[-1] > ma60 if closes and ma60 else None,
        "price_change_pct_3m": round(
            (closes[-1] - closes[0]) / closes[0] * 100, 2
        ) if len(closes) >= 2 else None,
        "52w_high":            max(closes) if closes else None,
        "52w_low":             min(closes) if closes else None,
    }


# ---------------------------------------------------------------------------
# ── Fundamentals ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_financial_statements(stock_id: str, expanded: bool = False) -> dict:
    """Quarterly income statement: EPS, gross margin, net margin."""
    # rows = _finmind_get("TaiwanStockFinancialStatements", stock_id, _start(400))
    days = 730 if expanded else 400
    rows = _finmind_get("TaiwanStockFinancialStatements", stock_id, _start(days))
    if not rows:
        return {}

    by_type: dict[str, float] = {}
    for r in rows:
        by_type[r.get("type", "")] = r.get("value")

    return {
        "eps":              by_type.get("EPS"),
        "gross_margin_pct": by_type.get("GrossMargin"),
        "net_margin_pct":   by_type.get("NetIncomeToStockholders"),
        "operating_income": by_type.get("OperatingIncome"),
        "revenue":          by_type.get("Revenue"),
    }


def get_valuation(stock_id: str) -> dict:
    """Daily P/E, P/B, and dividend yield."""
    rows = _finmind_get("TaiwanStockPER", stock_id, _start(30))
    if not rows:
        return {}
    latest = rows[-1]
    return {
        "pe_ratio":      latest.get("PER"),
        "pb_ratio":      latest.get("PBR"),
        "dividend_yield": latest.get("DividendYield"),
        "date":          latest.get("date"),
    }


def get_monthly_revenue(stock_id: str, expanded:bool = False) -> dict:
    """Monthly revenue with YoY and MoM growth rates."""
    months= 12 if expanded else 6
    rows = _finmind_get("TaiwanStockMonthRevenue", stock_id, _start(months * 31))
    if not rows:
        return {}

    sorted_rows = sorted(rows, key=lambda r: r.get("date", ""))
    latest      = sorted_rows[-1] if sorted_rows else {}
    prev        = sorted_rows[-2] if len(sorted_rows) >= 2 else {}

    rev_latest = latest.get("revenue", 0) or 0
    rev_prev   = prev.get("revenue", 1) or 1  # avoid div-zero

    consecutive_growth = sum(
        1 for i in range(1, len(sorted_rows))
        if (sorted_rows[i].get("revenue") or 0) > (sorted_rows[i - 1].get("revenue") or 0)
    )

    return {
        "latest_revenue":       rev_latest,
        "revenue_date":         latest.get("date"),
        "revenue_yoy_growth":   latest.get("revenue_year_over_year"),
        "revenue_mom_growth":   round((rev_latest - rev_prev) / rev_prev * 100, 2),
        "consecutive_growth_months": consecutive_growth,
    }


# ---------------------------------------------------------------------------
# ── Institutional Flow (bearish signal) ──────────────────────────────────
# ---------------------------------------------------------------------------

def get_institutional_flow(stock_id: str, days: int = 30) -> dict:
    """Net buy-sell by foreign investors, trust funds, and dealers."""
    rows = _finmind_get(
        "TaiwanStockInstitutionalInvestorsBuySell", stock_id, _start(days)
    )
    if not rows:
        return {}

    totals: dict[str, float] = {}
    for r in rows:
        name = r.get("name", "")
        net  = (r.get("buy") or 0) - (r.get("sell") or 0)
        totals[name] = totals.get(name, 0) + net

    total_net = sum(totals.values())
    return {
        "foreign_net":      totals.get("Foreign_Investor"),
        "trust_net":        totals.get("Investment_Trust"),
        "dealer_net":       totals.get("Dealer_self"),
        "total_inst_net":   total_net,
        "net_sentiment":    "BUYING" if total_net > 0 else "SELLING",
        "period_days":      days,
    }


# ---------------------------------------------------------------------------
# ── Retail Margin Risk ───────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_margin_balance(stock_id: str) -> dict:
    """
    Margin purchase vs short-sale balance.
    High margin purchase relative to short = retail crowding (bearish contrarian).
    """
    rows = _finmind_get("TaiwanStockMarginPurchaseShortSale", stock_id, _start(30))
    if not rows:
        return {}

    latest = rows[-1]
    margin_buy  = latest.get("MarginPurchaseBuy") or 0
    short_sell  = latest.get("ShortSaleSell") or 1
    ratio       = round(margin_buy / short_sell, 2)

    return {
        "margin_purchase":        latest.get("MarginPurchaseBuy"),
        "margin_purchase_sell":   latest.get("MarginPurchaseSell"),
        "short_sale_buy":         latest.get("ShortSaleBuy"),
        "short_sale_sell":        latest.get("ShortSaleSell"),
        "margin_balance":         latest.get("MarginPurchaseBalance"),
        "short_balance":          latest.get("ShortSaleBalance"),
        "margin_to_short_ratio":  ratio,
        "crowding_signal":        "HIGH" if ratio > 5 else "NORMAL" if ratio > 2 else "LOW",
        "date":                   latest.get("date"),
    }


# ---------------------------------------------------------------------------
# ── Balance Sheet Risk ───────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_balance_sheet(stock_id: str, expanded: bool = False) -> dict:
    """Quarterly assets, liabilities, D/E ratio, and CapEx."""
    days = 730 if expanded else 400
    rows = _finmind_get("TaiwanStockBalanceSheet", stock_id, _start(days))
    if not rows:
        return {}

    by_type: dict[str, float] = {}
    for r in rows:
        by_type[r.get("type", "")] = r.get("value")

    assets = by_type.get("TotalAssets") or 1
    liab   = by_type.get("TotalLiabilities") or 0
    equity = assets - liab

    return {
        "total_assets":      by_type.get("TotalAssets"),
        "total_liabilities": liab,
        "equity":            equity,
        "de_ratio":          round(liab / equity, 2) if equity else None,
        "capex":             by_type.get("CapitalExpenditures"),
        "cash":              by_type.get("CashAndCashEquivalents"),
        "current_assets":    by_type.get("CurrentAssets"),
        "current_liab":      by_type.get("CurrentLiabilities"),
    }


# ---------------------------------------------------------------------------
# ── Macro Environment ────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_fear_greed_index() -> dict:
    """
    CNN Fear & Greed Index (0 = extreme fear, 100 = extreme greed).
    Scores > 75 are contrarian sell signals; < 25 are contrarian buy signals.
    """
    try:
        resp = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        fg   = resp.json().get("fear_and_greed", {})
        score = float(fg.get("score", 50))

        if score >= 75:
            signal = "EXTREME_GREED"
        elif score >= 55:
            signal = "GREED"
        elif score >= 45:
            signal = "NEUTRAL"
        elif score >= 25:
            signal = "FEAR"
        else:
            signal = "EXTREME_FEAR"

        return {
            "score":        round(score, 1),
            "rating":       fg.get("rating"),
            "signal":       signal,
            "contrarian":   "BUY_SIGNAL" if score < 25 else "SELL_SIGNAL" if score > 75 else "NEUTRAL",
        }
    except Exception as exc:
        print(f"[tools] Fear & Greed error: {exc}")
        return {"score": None, "signal": "UNAVAILABLE"}


def get_twse_summary(stock_id: str) -> dict:
    """
    TWSE open API: basic trading summary for a stock (no token needed).
    Falls back gracefully if the endpoint changes.
    """
    rows = _twse_get(f"/exchangeReport/STOCK_DAY?stockNo={stock_id}")
    if not rows:
        return {}

    # TWSE returns a list; take the last entry
    latest = rows[-1] if isinstance(rows, list) else {}
    return {
        "twse_close":       latest.get("closingPrice"),
        "twse_change":      latest.get("change"),
        "twse_volume":      latest.get("tradeVolume"),
        "twse_date":        latest.get("date"),
    }


# ---------------------------------------------------------------------------
# ── Composite: full research bundle ─────────────────────────────────────
# ---------------------------------------------------------------------------

def fetch_all_research(stock_id: str, expanded: bool = False) -> dict:
    """
    Convenience function: fetch every dataset and return a single dict.
    Called by researcher_node — agents can also call individual tools above.
    """
    # print(f"[tools] Fetching all datasets for {stock_id}...")
    # return {
    #     "stock_id":           stock_id,
    #     "fetched_at":         datetime.now().isoformat(),
    #     "price":              get_price_data(stock_id),
    #     "financials":         get_financial_statements(stock_id),
    #     "valuation":          get_valuation(stock_id),
    #     "revenue":            get_monthly_revenue(stock_id),
    #     "institutional_flow": get_institutional_flow(stock_id),
    #     "margin_balance":     get_margin_balance(stock_id),
    #     "balance_sheet":      get_balance_sheet(stock_id),
    #     "macro":              get_fear_greed_index(),
    #     "twse":               get_twse_summary(stock_id),
    # }
    
    print(f"[tools] Fetching all datasets (Expanded={expanded}) for {stock_id}...")
    return {
        "stock_id":           stock_id,
        "fetched_at":         datetime.now().isoformat(),
        "price":              get_price_data(stock_id, expanded),
        "financials":         get_financial_statements(stock_id, expanded),
        "valuation":          get_valuation(stock_id),
        "revenue":            get_monthly_revenue(stock_id, expanded),
        "institutional_flow": get_institutional_flow(stock_id),
        "margin_balance":     get_margin_balance(stock_id),
        "balance_sheet":      get_balance_sheet(stock_id, expanded),
        "macro":              get_fear_greed_index(),
        "twse":               get_twse_summary(stock_id),
    }


# ---------------------------------------------------------------------------
# ── Validation helpers (used by verification.py) ─────────────────────────
# ---------------------------------------------------------------------------

def check_data_completeness(research_data: dict) -> tuple[bool, list[str]]:
    """
    Verify that essential fields are present and non-None.
    Returns (is_complete: bool, missing_fields: list[str]).
    """
    required = [
        ("price",              "latest_close"),
        ("financials",         "eps"),
        ("valuation",          "pe_ratio"),
        ("revenue",            "latest_revenue"),
        # ("institutional_flow", "foreign_net"),
        # ("macro",              "score"),
    ]
    missing = []
    for section, field in required:
        val = research_data.get(section, {}).get(field)
        if val is None:
            missing.append(f"{section}.{field}")

    return (len(missing) == 0, missing)



def recommendation_consistent(report: str, recommendation: str) -> bool:
    """
    Sanity check: does the report body support the stated recommendation?
    Returns False if obvious contradictions are found.
    """
    upper = report.upper()
    rec   = recommendation.upper()

    # If recommendation is BUY but report is full of bearish language
    if rec == "BUY" and upper.count("RISK") > upper.count("GROWTH") * 2:
        return False
    # If recommendation is SELL but report is mostly bullish
    if rec == "SELL" and upper.count("GROWTH") > upper.count("RISK") * 2:
        return False
    return True


