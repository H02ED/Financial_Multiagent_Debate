"""
researcher.py
-------------
Fetches real-time financial data from FinMind and TWSE APIs.

Retry logic:
  On first call  : standard date windows (3 months price, 1 year financials)
  On retry calls : wider windows (12 months price, 3 years financials) + TWSE fallback
  Max retries    : 2 (controlled by state["research_retry_count"])

Missing data is logged explicitly so the Analyst knows what's unavailable
vs what simply wasn't fetched yet.
"""

import os
import requests
from datetime import datetime, timedelta
from langchain_core.messages import HumanMessage
from state import AgentState

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
TWSE_API_URL    = "https://openapi.twse.com.tw/v1"
FINMIND_TOKEN   = os.environ.get("FINMIND_API_TOKEN", "")
MAX_RETRIES     = 2

# ---------------------------------------------------------------------------
# Core fetch helpers
# ---------------------------------------------------------------------------

def _finmind_fetch(dataset: str, stock_id: str, start_date: str) -> list[dict]:
    params = {
        "dataset":    dataset,
        "data_id":    stock_id,
        "start_date": start_date,
        "token":      FINMIND_TOKEN,
    }
    try:
        resp = requests.get(FINMIND_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        body = resp.json()
        if body.get("status") == 200:
            return body.get("data", [])
        print(f"[Researcher] FinMind {dataset}: {body.get('msg')}")
    except Exception as e:
        print(f"[Researcher] ERROR {dataset}: {e}")
    return []


def _twse_fetch(endpoint: str) -> list[dict]:
    try:
        resp = requests.get(
            TWSE_API_URL + endpoint, timeout=15,
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[Researcher] TWSE error {endpoint}: {e}")
    return []


def _start(days: int) -> str:
    return (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# Individual fetchers — each accepts a `wide` flag for retry mode
# ---------------------------------------------------------------------------

def _fetch_price(stock_id: str, wide: bool = False) -> dict:
    days  = 365 if wide else 120
    rows  = _finmind_fetch("TaiwanStockPrice", stock_id, _start(days))

    # TWSE fallback if FinMind returns nothing
    if not rows and wide:
        print(f"[Researcher] Trying TWSE fallback for price data...")
        twse_rows = _twse_fetch(f"/exchangeReport/STOCK_DAY_ALL")
        rows_for_stock = [r for r in twse_rows if r.get("Code") == stock_id]
        if rows_for_stock:
            r = rows_for_stock[-1]
            close = float(r.get("ClosingPrice", 0) or 0)
            return {
                "latest_close":        close,
                "latest_date":         r.get("Date"),
                "volume":              r.get("TradeVolume"),
                "ma20": None, "ma60": None,
                "above_ma60": None,
                "price_change_pct_3m": None,
                "source": "TWSE_fallback",
            }
        return {}

    if not rows:
        return {}

    closes = [float(r["close"]) for r in rows if r.get("close")]
    latest = rows[-1]
    ma20   = sum(closes[-20:]) / min(len(closes), 20) if closes else None
    ma60   = sum(closes[-60:]) / min(len(closes), 60) if closes else None

    return {
        "latest_close":        latest.get("close"),
        "latest_date":         latest.get("date"),
        "volume":              latest.get("Trading_Volume"),
        "ma20":                round(ma20, 2) if ma20 else None,
        "ma60":                round(ma60, 2) if ma60 else None,
        "above_ma60":          closes[-1] > ma60 if closes and ma60 else None,
        "price_change_pct_3m": round((closes[-1] - closes[0]) / closes[0] * 100, 2) if len(closes) >= 2 else None,
        "52w_high":            max(closes) if closes else None,
        "52w_low":             min(closes) if closes else None,
    }


def _fetch_financials(stock_id: str, wide: bool = False) -> dict:
    """
    Try multiple FinMind datasets to get EPS and margin data.
    Primary: TaiwanStockFinancialStatements
    Fallback: TaiwanStockBalanceSheet (has some overlap) + TaiwanStockProfitLossStatement
    """
    days = 1095 if wide else 400   # 3 years on retry vs 13 months normally
    rows = _finmind_fetch("TaiwanStockFinancialStatements", stock_id, _start(days))

    by_type: dict[str, float] = {}
    for r in rows:
        t = r.get("type", "")
        v = r.get("value")
        if v is not None:
            by_type[t] = v

    result = {
        "eps":          by_type.get("EPS"),
        "gross_margin": by_type.get("GrossMargin"),
        "net_margin":   by_type.get("NetIncomeToStockholders"),
        "operating_revenue": by_type.get("OperatingRevenue"),
        "operating_income":  by_type.get("OperatingIncome"),
    }

    # If gross_margin still missing, try to compute from income statement
    if result["gross_margin"] is None and wide:
        print("[Researcher] Trying TaiwanStockProfitLossStatement for margin data...")
        pnl = _finmind_fetch("TaiwanStockProfitLossStatement", stock_id, _start(days))
        pnl_types: dict[str, float] = {}
        for r in pnl:
            t = r.get("origin_name", r.get("type", ""))
            v = r.get("value")
            if v is not None:
                pnl_types[t] = v

        # Try common field names across FinMind versions
        for key in ("毛利率", "GrossProfit", "gross_profit_margin", "GrossMargin"):
            if key in pnl_types:
                result["gross_margin"] = pnl_types[key]
                break

        for key in ("營業利益率", "OperatingIncomeRatio", "NetIncomeRatio"):
            if key in pnl_types and result["net_margin"] is None:
                result["net_margin"] = pnl_types[key]
                break

        # Log all available keys on wide retry so we can debug
        if pnl_types:
            print(f"[Researcher] P&L keys available: {list(pnl_types.keys())[:20]}")

    return result


def _fetch_per(stock_id: str, wide: bool = False) -> dict:
    days = 90 if wide else 30
    rows = _finmind_fetch("TaiwanStockPER", stock_id, _start(days))
    if not rows:
        return {}
    latest = rows[-1]
    return {
        "pe_ratio":       latest.get("PER"),
        "pb_ratio":       latest.get("PBR"),
        "dividend_yield": latest.get("DividendYield"),
    }


def _fetch_revenue(stock_id: str, wide: bool = False) -> dict:
    days = 365 if wide else 180
    rows = _finmind_fetch("TaiwanStockMonthRevenue", stock_id, _start(days))
    if not rows:
        return {}
    rows = sorted(rows, key=lambda r: r.get("date", ""))
    latest = rows[-1]
    prev   = rows[-2] if len(rows) >= 2 else {}
    rev_l  = latest.get("revenue") or 0
    rev_p  = prev.get("revenue") or 1
    return {
        "latest_revenue":           rev_l,
        "revenue_date":             latest.get("date"),
        "revenue_yoy_growth":       latest.get("revenue_year_over_year"),
        "revenue_mom_growth_pct":   round((rev_l - rev_p) / rev_p * 100, 2),
        "consecutive_growth_months": sum(
            1 for i in range(1, len(rows))
            if (rows[i].get("revenue") or 0) > (rows[i-1].get("revenue") or 0)
        ),
    }


def _fetch_institutional_flow(stock_id: str, wide: bool = False) -> dict:
    days = 60 if wide else 30
    rows = _finmind_fetch("TaiwanStockInstitutionalInvestorsBuySell", stock_id, _start(days))
    if not rows:
        return {}
    totals: dict[str, float] = {}
    for r in rows:
        name = r.get("name", "")
        totals[name] = totals.get(name, 0) + (r.get("buy") or 0) - (r.get("sell") or 0)
    total_net = sum(totals.values())
    return {
        "foreign_net":    totals.get("Foreign_Investor"),
        "trust_net":      totals.get("Investment_Trust"),
        "dealer_net":     totals.get("Dealer_self"),
        "total_inst_net": total_net,
        "net_sentiment":  "BUYING" if total_net > 0 else "SELLING",
        "period_days":    days,
    }


def _fetch_margin_balance(stock_id: str, wide: bool = False) -> dict:
    days = 60 if wide else 30
    rows = _finmind_fetch("TaiwanStockMarginPurchaseShortSale", stock_id, _start(days))
    if not rows:
        return {}
    latest = rows[-1]
    mb = latest.get("MarginPurchaseBuy") or 0
    ss = latest.get("ShortSaleSell") or 1
    return {
        "margin_purchase":       latest.get("MarginPurchaseBuy"),
        "short_sale":            latest.get("ShortSaleSell"),
        "margin_balance":        latest.get("MarginPurchaseBalance"),
        "short_balance":         latest.get("ShortSaleBalance"),
        "margin_to_short_ratio": round(mb / ss, 2),
        "crowding_signal":       "HIGH" if mb / ss > 5 else "NORMAL" if mb / ss > 2 else "LOW",
        "date":                  latest.get("date"),
    }


def _fetch_balance_sheet(stock_id: str, wide: bool = False) -> dict:
    days = 1095 if wide else 400
    rows = _finmind_fetch("TaiwanStockBalanceSheet", stock_id, _start(days))
    if not rows:
        return {}
    by_type: dict[str, float] = {}
    for r in rows:
        t = r.get("type", "")
        v = r.get("value")
        if v is not None:
            by_type[t] = v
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
    }


def _fetch_macro() -> dict:
    try:
        resp = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            timeout=10, headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        fg    = resp.json().get("fear_and_greed", {})
        score = float(fg.get("score", 50))
        if score >= 75:   signal = "EXTREME_GREED"
        elif score >= 55: signal = "GREED"
        elif score >= 45: signal = "NEUTRAL"
        elif score >= 25: signal = "FEAR"
        else:             signal = "EXTREME_FEAR"
        return {
            "score":      round(score, 1),
            "rating":     fg.get("rating"),
            "signal":     signal,
            "contrarian": "BUY_SIGNAL" if score < 25 else "SELL_SIGNAL" if score > 75 else "NEUTRAL",
        }
    except Exception as e:
        print(f"[Researcher] Fear & Greed error: {e}")
        return {"score": None, "signal": "UNAVAILABLE"}

# ---------------------------------------------------------------------------
# Data quality check
# ---------------------------------------------------------------------------

CRITICAL_FIELDS = [
    ("price",       "latest_close",   "Current stock price"),
    ("financials",  "eps",            "Earnings per share"),
    ("valuation",   "pe_ratio",       "P/E ratio"),
    ("revenue",     "latest_revenue", "Monthly revenue"),
]

IMPORTANT_FIELDS = [
    ("financials",  "gross_margin",   "Gross margin %"),
    ("financials",  "net_margin",     "Net margin %"),
    ("institutional_flow", "foreign_net", "Foreign investor flow"),
    ("balance_sheet", "total_assets", "Balance sheet"),
]

def _assess_data_quality(data: dict) -> tuple[bool, list[str], list[str]]:
    """
    Returns (critical_ok, missing_critical, missing_important).
    critical_ok = False means we should retry.
    """
    missing_critical  = []
    missing_important = []

    for section, field, label in CRITICAL_FIELDS:
        if data.get(section, {}).get(field) is None:
            missing_critical.append(f"{label} ({section}.{field})")

    for section, field, label in IMPORTANT_FIELDS:
        if data.get(section, {}).get(field) is None:
            missing_important.append(f"{label} ({section}.{field})")

    return (len(missing_critical) == 0, missing_critical, missing_important)

# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------

def researcher_node(state: AgentState) -> AgentState:
    stock_id    = state.get("stock_id", "2330")
    retry_count = state.get("research_retry_count", 0)
    wide        = retry_count > 0   # use wider windows on retries

    print(f"\n[Researcher] Fetching data for {stock_id} "
          f"(attempt {retry_count + 1}, wide={wide})...")

    data = {
        "stock_id":           stock_id,
        "fetched_at":         datetime.now().isoformat(),
        "fetch_attempt":      retry_count + 1,
        "price":              _fetch_price(stock_id, wide),
        "financials":         _fetch_financials(stock_id, wide),
        "valuation":          _fetch_per(stock_id, wide),
        "revenue":            _fetch_revenue(stock_id, wide),
        "institutional_flow": _fetch_institutional_flow(stock_id, wide),
        "margin_balance":     _fetch_margin_balance(stock_id, wide),
        "balance_sheet":      _fetch_balance_sheet(stock_id, wide),
        "macro":              _fetch_macro(),
    }

    critical_ok, missing_crit, missing_imp = _assess_data_quality(data)

    # Summary log
    print(f"[Researcher] Close      : {data['price'].get('latest_close')}")
    print(f"[Researcher] EPS        : {data['financials'].get('eps')}")
    print(f"[Researcher] Gross mgn  : {data['financials'].get('gross_margin')}")
    print(f"[Researcher] P/E        : {data['valuation'].get('pe_ratio')}")
    print(f"[Researcher] Revenue YoY: {data['revenue'].get('revenue_yoy_growth')}")
    print(f"[Researcher] Missing (critical) : {missing_crit}")
    print(f"[Researcher] Missing (important): {missing_imp}")

    # Build data coverage note to pass to the analyst
    coverage_lines = []
    if missing_crit:
        coverage_lines.append(
            f"⚠️ CRITICAL DATA MISSING (retry {retry_count+1}/{MAX_RETRIES}): "
            + ", ".join(missing_crit)
        )
    if missing_imp:
        coverage_lines.append(
            "ℹ️ IMPORTANT DATA UNAVAILABLE (not a blocker): "
            + ", ".join(missing_imp)
        )
    if not missing_crit and not missing_imp:
        coverage_lines.append("✅ All key data fields successfully retrieved.")

    data["coverage_note"] = "\n".join(coverage_lines)
    data["missing_critical"]  = missing_crit
    data["missing_important"] = missing_imp

    msg = HumanMessage(
        content=f"[Researcher] Fetch attempt {retry_count+1} complete for {stock_id}. "
                + data["coverage_note"],
        name="researcher",
    )

    return {
        **state,
        "research_data":        data,
        "data_complete":        critical_ok,
        "missing_fields":       missing_crit + missing_imp,
        "research_retry_count": retry_count + 1,
        "messages":             [msg],
    }
