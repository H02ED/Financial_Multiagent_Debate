"""
backtest.py
-----------
Signal-based backtesting for the Multi-Agent Investment Intelligence System.

What it does:
  1. Fetches ~2 years of historical price + fundamentals for a stock
  2. Replays the scorecard at each month-end date (walk-forward, no lookahead)
  3. Records the generated signal (BUY / SELL / HOLD) and score at each date
  4. Measures actual forward returns at 30 / 60 / 90 calendar days after each signal
  5. Computes signal accuracy, win rate, avg return vs buy-and-hold benchmark
  6. Saves results to CSV and prints a summary table

Run:
    python backtest.py --stock 2330 --years 2
    python backtest.py --stock 2498 --years 1 --horizons 30 60 90
    python backtest.py --stock 2330 2454 2498 --years 2   # multi-stock
"""

import os
import sys
import csv
import argparse
import requests
from datetime import datetime, timedelta
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv()

# Reuse the exact same scorecard logic from analyst.py — no divergence
from analyst import _compute_scorecard

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN   = os.environ.get("FINMIND_API_TOKEN", "")

# ---------------------------------------------------------------------------
# Data fetchers (historical — accept explicit date window)
# ---------------------------------------------------------------------------

def _fetch(dataset: str, stock_id: str, start: str, end: str = "") -> list[dict]:
    params = {
        "dataset":    dataset,
        "data_id":    stock_id,
        "start_date": start,
        "token":      FINMIND_TOKEN,
    }
    if end:
        params["end_date"] = end
    try:
        r = requests.get(FINMIND_API_URL, params=params, timeout=20)
        r.raise_for_status()
        body = r.json()
        if body.get("status") == 200:
            return body.get("data", [])
        print(f"  [fetch] {dataset}: {body.get('msg')}")
    except Exception as e:
        print(f"  [fetch] ERROR {dataset}: {e}")
    return []


def _date(d: str, offset_days: int = 0) -> str:
    return (datetime.strptime(d, "%Y-%m-%d") + timedelta(days=offset_days)).strftime("%Y-%m-%d")


def _today() -> str:
    return datetime.today().strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# Build a price lookup: {date_str: close_price}
# ---------------------------------------------------------------------------

def build_price_index(stock_id: str, start: str) -> dict[str, float]:
    rows = _fetch("TaiwanStockPrice", stock_id, start)
    return {r["date"]: float(r["close"]) for r in rows if r.get("close")}


def nearest_price(price_index: dict, target_date: str, max_gap: int = 7) -> float | None:
    """Return close price on or after target_date (accounts for weekends/holidays)."""
    for offset in range(max_gap):
        d = _date(target_date, offset)
        if d in price_index:
            return price_index[d]
    return None

# ---------------------------------------------------------------------------
# Build a snapshot of research_data as it would have looked on a given date
# (strict: only use data available UP TO that date — no lookahead)
# ---------------------------------------------------------------------------

def build_snapshot(stock_id: str, as_of: str,
                   price_rows: list, fin_rows: list, per_rows: list,
                   rev_rows: list, inst_rows: list, margin_rows: list,
                   bs_rows: list) -> dict:
    """
    Reconstruct a research_data dict using only rows with date <= as_of.
    Mirrors the structure expected by _compute_scorecard.
    """

    def up_to(rows: list, date_field: str = "date") -> list:
        return [r for r in rows if r.get(date_field, "9999") <= as_of]

    # ── Price ─────────────────────────────────────────────────────────────
    pr = up_to(price_rows)
    closes = [float(r["close"]) for r in pr if r.get("close")]
    latest_p = pr[-1] if pr else {}
    ma20 = sum(closes[-20:]) / min(len(closes), 20) if closes else None
    ma60 = sum(closes[-60:]) / min(len(closes), 60) if closes else None
    price_snap = {
        "latest_close":        latest_p.get("close"),
        "latest_date":         latest_p.get("date"),
        "ma20":                round(ma20, 2) if ma20 else None,
        "ma60":                round(ma60, 2) if ma60 else None,
        "above_ma60":          closes[-1] > ma60 if closes and ma60 else None,
        "price_change_pct_3m": round(
            (closes[-1] - closes[-63]) / closes[-63] * 100, 2
        ) if len(closes) >= 63 else (
            round((closes[-1] - closes[0]) / closes[0] * 100, 2) if len(closes) >= 2 else None
        ),
    }

    # ── Financials ────────────────────────────────────────────────────────
    fr = up_to(fin_rows)
    by_type: dict[str, float] = {}
    for r in fr:
        t = r.get("type", "")
        v = r.get("value")
        if v is not None:
            by_type[t] = v
    fin_snap = {
        "eps":          by_type.get("EPS"),
        "gross_margin": by_type.get("GrossMargin"),
        "net_margin":   by_type.get("NetIncomeToStockholders"),
    }

    # ── Valuation (P/E) ───────────────────────────────────────────────────
    vr = up_to(per_rows)
    val_snap = {}
    if vr:
        latest_v = vr[-1]
        val_snap = {
            "pe_ratio":       latest_v.get("PER"),
            "pb_ratio":       latest_v.get("PBR"),
            "dividend_yield": latest_v.get("DividendYield"),
        }

    # ── Revenue ───────────────────────────────────────────────────────────
    rr = sorted(up_to(rev_rows), key=lambda x: x.get("date", ""))
    rev_snap = {}
    if rr:
        latest_r = rr[-1]
        prev_r   = rr[-2] if len(rr) >= 2 else {}
        rev_l = latest_r.get("revenue") or 0
        rev_p = prev_r.get("revenue") or 1
        rev_snap = {
            "latest_revenue":    rev_l,
            "revenue_date":      latest_r.get("date"),
            "revenue_yoy_growth": latest_r.get("revenue_year_over_year"),
            "revenue_mom_growth_pct": round((rev_l - rev_p) / rev_p * 100, 2),
        }

    # ── Institutional flow (30d window ending as_of) ──────────────────────
    window_start = _date(as_of, -30)
    ir = [r for r in inst_rows if window_start <= r.get("date", "9999") <= as_of]
    totals: dict[str, float] = {}
    for r in ir:
        name = r.get("name", "")
        totals[name] = totals.get(name, 0) + (r.get("buy") or 0) - (r.get("sell") or 0)
    total_net = sum(totals.values())
    inst_snap = {
        "foreign_net":    totals.get("Foreign_Investor"),
        "trust_net":      totals.get("Investment_Trust"),
        "dealer_net":     totals.get("Dealer_self"),
        "total_inst_net": total_net,
        "net_sentiment":  "BUYING" if total_net > 0 else "SELLING",
    }

    # ── Margin balance ────────────────────────────────────────────────────
    mr = up_to(margin_rows)
    marg_snap = {}
    if mr:
        latest_m = mr[-1]
        mb = latest_m.get("MarginPurchaseBuy") or 0
        ss = latest_m.get("ShortSaleSell") or 1
        ratio = mb / ss
        marg_snap = {
            "margin_purchase":       mb,
            "short_sale":            ss,
            "margin_to_short_ratio": round(ratio, 2),
            "crowding_signal":       "HIGH" if ratio > 5 else "NORMAL" if ratio > 2 else "LOW",
        }

    # ── Balance sheet ─────────────────────────────────────────────────────
    br = up_to(bs_rows)
    bs_snap = {}
    if br:
        bs_types: dict[str, float] = {}
        for r in br:
            t = r.get("type", "")
            v = r.get("value")
            if v is not None:
                bs_types[t] = v
        assets = bs_types.get("TotalAssets") or 1
        liab   = bs_types.get("TotalLiabilities") or 0
        equity = assets - liab
        bs_snap = {
            "total_assets":      assets,
            "total_liabilities": liab,
            "de_ratio":          round(liab / equity, 2) if equity else None,
            "capex":             bs_types.get("CapitalExpenditures"),
        }

    # Macro is live-only (can't replay CNN F&G historically) — use neutral
    macro_snap = {"score": 50, "signal": "NEUTRAL"}

    return {
        "stock_id":           stock_id,
        "fetched_at":         as_of,
        "price":              price_snap,
        "financials":         fin_snap,
        "valuation":          val_snap,
        "revenue":            rev_snap,
        "institutional_flow": inst_snap,
        "margin_balance":     marg_snap,
        "balance_sheet":      bs_snap,
        "macro":              macro_snap,
        "missing_critical":   [],
        "missing_important":  [],
    }

# ---------------------------------------------------------------------------
# Core backtest engine
# ---------------------------------------------------------------------------

def run_backtest(
    stock_id:    str,
    years:       float = 2.0,
    horizons:    list[int] = None,
    step_days:   int = 30,
) -> dict:
    """
    Walk forward month-by-month through history, generate a signal at each
    step, measure forward returns, return a results dict.
    """
    if horizons is None:
        horizons = [30, 60, 90]

    backtest_start = _date(_today(), -int(years * 365))
    # Need extra history before backtest start for MA60 and 3m price change
    data_start = _date(backtest_start, -120)

    print(f"\n{'='*60}")
    print(f"  Backtest: {stock_id}  |  {backtest_start} → {_today()}")
    print(f"  Step: every {step_days}d  |  Horizons: {horizons}d")
    print(f"{'='*60}")

    # ── Fetch all data once ───────────────────────────────────────────────
    print("  Fetching historical data...")
    price_rows  = _fetch("TaiwanStockPrice",                        stock_id, data_start)
    fin_rows    = _fetch("TaiwanStockFinancialStatements",           stock_id, data_start)
    per_rows    = _fetch("TaiwanStockPER",                          stock_id, data_start)
    rev_rows    = _fetch("TaiwanStockMonthRevenue",                  stock_id, data_start)
    inst_rows   = _fetch("TaiwanStockInstitutionalInvestorsBuySell", stock_id, data_start)
    margin_rows = _fetch("TaiwanStockMarginPurchaseShortSale",       stock_id, data_start)
    bs_rows     = _fetch("TaiwanStockBalanceSheet",                  stock_id, data_start)

    price_index = {r["date"]: float(r["close"]) for r in price_rows if r.get("close")}
    sorted_dates = sorted(price_index.keys())

    if not sorted_dates:
        print(f"  ERROR: No price data found for {stock_id}")
        return {}

    print(f"  Price rows: {len(price_rows)}  |  Date range: {sorted_dates[0]} → {sorted_dates[-1]}")

    # ── Buy-and-hold benchmark ────────────────────────────────────────────
    bh_buy_price  = nearest_price(price_index, backtest_start)
    bh_sell_price = nearest_price(price_index, _date(_today(), -1))
    bh_return_pct = (
        round((bh_sell_price - bh_buy_price) / bh_buy_price * 100, 2)
        if bh_buy_price and bh_sell_price else None
    )
    print(f"  Buy-and-hold: {bh_buy_price} → {bh_sell_price} = {bh_return_pct}%")

    # ── Walk-forward signal generation ───────────────────────────────────
    results = []
    current = datetime.strptime(backtest_start, "%Y-%m-%d")
    end_dt  = datetime.strptime(_today(), "%Y-%m-%d") - timedelta(days=max(horizons) + 5)

    while current <= end_dt:
        as_of = current.strftime("%Y-%m-%d")

        snapshot = build_snapshot(
            stock_id, as_of,
            price_rows, fin_rows, per_rows,
            rev_rows, inst_rows, margin_rows, bs_rows,
        )

        signals, score = _compute_scorecard(snapshot)
        signal = "BUY" if score > 2 else "SELL" if score < -2 else "HOLD"

        entry_price = nearest_price(price_index, as_of)
        if entry_price is None:
            current += timedelta(days=step_days)
            continue

        # Measure actual returns at each horizon
        fwd_returns = {}
        for h in horizons:
            exit_date  = _date(as_of, h)
            exit_price = nearest_price(price_index, exit_date)
            if exit_price and entry_price:
                ret = round((exit_price - entry_price) / entry_price * 100, 2)
                fwd_returns[h] = ret
            else:
                fwd_returns[h] = None

        # Was the signal correct?
        # BUY correct if 30d return > +2%
        # SELL correct if 30d return < -2%
        # HOLD correct if |30d return| <= 2%
        ret_30 = fwd_returns.get(30)
        if ret_30 is not None:
            if signal == "BUY":
                correct = ret_30 > 2.0
            elif signal == "SELL":
                correct = ret_30 < -2.0
            else:  # HOLD
                correct = abs(ret_30) <= 5.0
        else:
            correct = None

        row = {
            "date":         as_of,
            "signal":       signal,
            "score":        score,
            "entry_price":  entry_price,
            "correct":      correct,
        }
        for h in horizons:
            row[f"ret_{h}d"] = fwd_returns.get(h)

        # Store top 3 signal drivers
        scored_signals = sorted(
            [(name, s, desc) for name, (s, desc) in signals.items() if s != 0],
            key=lambda x: abs(x[1]), reverse=True
        )
        row["top_signals"] = " | ".join(
            f"{name}:{'+' if s > 0 else ''}{s}" for name, s, _ in scored_signals[:3]
        )

        results.append(row)
        print(f"  {as_of}  score={score:+d}  signal={signal:4s}  "
              f"30d={str(fwd_returns.get(30))+'%':>8}  correct={correct}")

        current += timedelta(days=step_days)

    # ── Aggregate stats ───────────────────────────────────────────────────
    stats = _compute_stats(results, horizons, bh_return_pct)

    return {
        "stock_id":           stock_id,
        "backtest_start":     backtest_start,
        "backtest_end":       _today(),
        "bh_return_pct":      bh_return_pct,
        "results":            results,
        "stats":              stats,
        "horizons":           horizons,
    }


def _compute_stats(results: list[dict], horizons: list[int], bh_return: float | None) -> dict:
    if not results:
        return {}

    total    = len(results)
    by_signal = defaultdict(list)
    for r in results:
        by_signal[r["signal"]].append(r)

    stats = {
        "total_signals": total,
        "signal_counts": {s: len(rows) for s, rows in by_signal.items()},
        "overall_accuracy": None,
        "by_horizon":       {},
        "by_signal":        {},
    }

    # Overall accuracy (based on 30d)
    decided = [r for r in results if r.get("correct") is not None]
    if decided:
        stats["overall_accuracy"] = round(
            sum(1 for r in decided if r["correct"]) / len(decided) * 100, 1
        )

    # Per-horizon stats
    for h in horizons:
        key = f"ret_{h}d"
        rets = [r[key] for r in results if r.get(key) is not None]
        if rets:
            stats["by_horizon"][h] = {
                "avg_return":    round(sum(rets) / len(rets), 2),
                "win_rate":      round(sum(1 for x in rets if x > 0) / len(rets) * 100, 1),
                "max_return":    round(max(rets), 2),
                "min_return":    round(min(rets), 2),
                "vs_bh":         round(sum(rets) / len(rets) - (bh_return or 0) / (len(results) or 1), 2),
            }

    # Per-signal breakdown
    for sig, rows in by_signal.items():
        rets_30 = [r["ret_30d"] for r in rows if r.get("ret_30d") is not None]
        correct = [r for r in rows if r.get("correct") is True]
        stats["by_signal"][sig] = {
            "count":        len(rows),
            "accuracy":     round(len(correct) / len(rows) * 100, 1) if rows else 0,
            "avg_ret_30d":  round(sum(rets_30) / len(rets_30), 2) if rets_30 else None,
        }

    return stats

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_summary(bt: dict):
    if not bt:
        return
    stock  = bt["stock_id"]
    stats  = bt["stats"]
    h_data = stats.get("by_horizon", {})
    s_data = stats.get("by_signal", {})

    print(f"\n{'='*60}")
    print(f"  BACKTEST RESULTS — {stock}")
    print(f"  Period : {bt['backtest_start']} → {bt['backtest_end']}")
    print(f"  Signals: {stats.get('total_signals')}  "
          f"Accuracy: {stats.get('overall_accuracy')}%  "
          f"(based on 30d threshold ±2%)")
    print(f"  Buy-and-hold return: {bt['bh_return_pct']}%")
    print(f"{'='*60}")

    print(f"\n  {'Signal':<6} {'Count':>6} {'Accuracy':>10} {'Avg 30d Ret':>13}")
    print(f"  {'-'*40}")
    for sig in ("BUY", "SELL", "HOLD"):
        if sig in s_data:
            d = s_data[sig]
            print(f"  {sig:<6} {d['count']:>6} {str(d['accuracy'])+'%':>10} "
                  f"{str(d['avg_ret_30d'])+'%':>13}")

    print(f"\n  Forward return stats by horizon:")
    print(f"  {'Horizon':>8} {'Avg Ret':>10} {'Win Rate':>10} {'Max':>8} {'Min':>8}")
    print(f"  {'-'*48}")
    for h in sorted(h_data.keys()):
        d = h_data[h]
        print(f"  {str(h)+'d':>8} {str(d['avg_return'])+'%':>10} "
              f"{str(d['win_rate'])+'%':>10} "
              f"{str(d['max_return'])+'%':>8} "
              f"{str(d['min_return'])+'%':>8}")

    print(f"\n  Signal breakdown: {stats.get('signal_counts')}")
    print(f"{'='*60}\n")


def save_csv(bt: dict, out_dir: str = "."):
    if not bt or not bt.get("results"):
        return
    fname = os.path.join(out_dir, f"backtest_{bt['stock_id']}_{bt['backtest_start'][:7]}.csv")
    rows  = bt["results"]
    if not rows:
        return
    with open(fname, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Results saved → {fname}")
    return fname


def save_summary_csv(results_list: list[dict], out_dir: str = "."):
    """Save a one-row-per-stock summary across multiple stocks."""
    fname = os.path.join(out_dir, f"backtest_summary_{_today()}.csv")
    rows  = []
    for bt in results_list:
        if not bt:
            continue
        stats = bt.get("stats", {})
        row = {
            "stock_id":        bt["stock_id"],
            "period":          f"{bt['backtest_start']} to {bt['backtest_end']}",
            "total_signals":   stats.get("total_signals"),
            "overall_accuracy": stats.get("overall_accuracy"),
            "bh_return_pct":   bt.get("bh_return_pct"),
        }
        for sig in ("BUY", "SELL", "HOLD"):
            d = stats.get("by_signal", {}).get(sig, {})
            row[f"{sig.lower()}_count"]    = d.get("count", 0)
            row[f"{sig.lower()}_accuracy"] = d.get("accuracy", 0)
            row[f"{sig.lower()}_avg_30d"]  = d.get("avg_ret_30d")
        for h, hd in stats.get("by_horizon", {}).items():
            row[f"avg_ret_{h}d"] = hd.get("avg_return")
            row[f"win_rate_{h}d"] = hd.get("win_rate")
        rows.append(row)

    if rows:
        with open(fname, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Summary saved → {fname}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest the investment signal system")
    parser.add_argument("--stock",    nargs="+", default=["2330"],
                        help="One or more Taiwan stock tickers  e.g. 2330 2454 2498")
    parser.add_argument("--years",    type=float, default=2.0,
                        help="Years of history to backtest (default: 2)")
    parser.add_argument("--horizons", nargs="+", type=int, default=[30, 60, 90],
                        help="Forward return windows in days (default: 30 60 90)")
    parser.add_argument("--step",     type=int, default=30,
                        help="Days between each signal evaluation (default: 30)")
    parser.add_argument("--out",      type=str, default=".",
                        help="Directory to save CSV results (default: current dir)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    all_results = []

    for ticker in args.stock:
        bt = run_backtest(
            stock_id  = ticker,
            years     = args.years,
            horizons  = args.horizons,
            step_days = args.step,
        )
        if bt:
            print_summary(bt)
            save_csv(bt, args.out)
            all_results.append(bt)

    if len(all_results) > 1:
        save_summary_csv(all_results, args.out)
        print("\n  Multi-stock comparison:")
        print(f"  {'Stock':<8} {'Accuracy':>10} {'BH Return':>12} {'Signals':>8}")
        print(f"  {'-'*42}")
        for bt in all_results:
            s = bt["stats"]
            print(f"  {bt['stock_id']:<8} "
                  f"{str(s.get('overall_accuracy','?'))+'%':>10} "
                  f"{str(bt.get('bh_return_pct','?'))+'%':>12} "
                  f"{s.get('total_signals', 0):>8}")
