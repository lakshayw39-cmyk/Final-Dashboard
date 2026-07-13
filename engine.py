"""
engine.py — indicators, strategy plumbing, and the shared event-driven
portfolio backtester used by every strategy in the lab.

Unified execution model (identical for all strategies — no look-ahead):
  * signals are evaluated on the CLOSE of bar i  ->  entry at OPEN of i+1
  * the hard stop is intrabar and conservative: a gap through the stop
    fills at the open, otherwise at the stop price; on any bar the stop
    resolves BEFORE profit targets
  * profit targets (optional per strategy) fill intrabar at the target
  * rule exits (Kijun trail, MA cross-back, channel exit, ...) are
    evaluated on the close  ->  the position exits at the NEXT open
  * trailing stops ratchet on the close of a completed bar and only
    apply from the following bar onward
  * one position per underlier; positions capped at MAX_POSITIONS
  * pandas-3.0 safe: boolean shifts always use fill_value / astype(bool)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

# ─── Portfolio conventions (shared house rules) ──────────────────────────────
CAPITAL = 100_000.0
PER_TRADE = 5_000.0
MAX_POSITIONS = 20
COMM_PER_SHARE = 0.005
COMM_MIN = 1.00

# Ichimoku settings (standard 9 / 26 / 52, displacement 26)
TENKAN_N, KIJUN_N, SENKOU_B_N, DISP = 9, 26, 52, 26
CHIKOU_WIN = 11           # clean-breakout window centred on the Chikou bar
CROSS_MAX_AGE = 40        # Shiomega: how recent the TK cross must be
SLOPE_LB = 3              # bars used for Tenkan / Kijun slope
SWING_N = 10
ATR_N = 14


# ─── Indicators ──────────────────────────────────────────────────────────────
def _donchian_mid(hi: pd.Series, lo: pd.Series, n: int) -> pd.Series:
    return (hi.rolling(n).max() + lo.rolling(n).min()) / 2


def ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """Standard displaced-cloud Ichimoku (matches the v6 dashboard and the
    Shiomega engine). fut_a / fut_b are the UNSHIFTED spans — i.e. the cloud
    being projected 26 bars ahead — used for future-cloud colour checks."""
    d = df.copy()
    hi, lo = d["High"], d["Low"]
    d["tenkan"] = _donchian_mid(hi, lo, TENKAN_N)
    d["kijun"] = _donchian_mid(hi, lo, KIJUN_N)
    fut_a = (d["tenkan"] + d["kijun"]) / 2
    fut_b = _donchian_mid(hi, lo, SENKOU_B_N)
    d["fut_a"], d["fut_b"] = fut_a, fut_b
    d["senkou_a"] = fut_a.shift(DISP)
    d["senkou_b"] = fut_b.shift(DISP)
    d["cloud_top"] = np.maximum(d["senkou_a"], d["senkou_b"])
    d["cloud_bot"] = np.minimum(d["senkou_a"], d["senkou_b"])
    return d


def atr(df: pd.DataFrame, n: int = ATR_N) -> pd.Series:
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    pc = cl.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    up, dn = hi.diff(), -lo.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pc = cl.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_.replace(0, np.nan)
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0)


def vwma(df: pd.DataFrame, n: int = 50) -> pd.Series:
    pv = (df["Close"] * df["Volume"]).rolling(n).sum()
    v = df["Volume"].rolling(n).sum()
    return pv / v.replace(0, np.nan)


# TK crosses & clean Chikou breakouts (Shiomega definitions)
def gold_cross(d: pd.DataFrame) -> pd.Series:
    return ((d["tenkan"] > d["kijun"])
            & (d["tenkan"].shift(1) <= d["kijun"].shift(1))).fillna(False)


def death_cross(d: pd.DataFrame) -> pd.Series:
    return ((d["tenkan"] < d["kijun"])
            & (d["tenkan"].shift(1) >= d["kijun"].shift(1))).fillna(False)


def chikou_break_up(d: pd.DataFrame) -> pd.Series:
    """Close clears the CHIKOU_WIN-bar HIGH window centred on the Chikou
    position (bars -31 … -21 for the daily defaults)."""
    ref = d["High"].rolling(CHIKOU_WIN).max().shift(DISP - CHIKOU_WIN // 2)
    return (d["Close"] > ref).fillna(False)


def chikou_break_down(d: pd.DataFrame) -> pd.Series:
    ref = d["Low"].rolling(CHIKOU_WIN).min().shift(DISP - CHIKOU_WIN // 2)
    return (d["Close"] < ref).fillna(False)


def recent(flag: pd.Series, window: int) -> pd.Series:
    """True if `flag` fired within the last `window` bars (inclusive).
    pandas-3.0 safe (no rolling on bool dtype)."""
    return flag.astype("float64").rolling(window + 1, min_periods=1).max() > 0


def bars_since(flag: pd.Series) -> pd.Series:
    idx = np.arange(len(flag), dtype=float)
    last = pd.Series(np.where(flag.to_numpy(dtype=bool), idx, np.nan),
                     index=flag.index).ffill()
    return pd.Series(idx, index=flag.index) - last


# ─── Strategy plumbing ───────────────────────────────────────────────────────
@dataclass
class ExitSpec:
    """How a strategy manages an open position (on top of the hard stop).

    targets        : ((kind, value, frac_of_remaining), ...)
                     kind "r"   -> level = entry ± value * initial risk
                     kind "pct" -> level = entry * (1 ± value)
    breakeven_after: after this target index fills, ratchet stop to entry
    stop_pct       : if set, overrides the stop column with a fixed % of
                     the actual entry fill (e.g. 0.10 = 10 % stop)
    rule_exit      : use the long_exit / short_exit columns (close-based
                     -> exit next open); label shows in the trade log
    trail_cols     : use long_trail / short_trail ratcheting stop columns
    max_bars       : time stop -> exit at the next open
    """
    targets: tuple = ()
    breakeven_after: int | None = None
    stop_pct: float | None = None
    rule_exit: bool = False
    rule_label: str = "RULE_EXIT"
    trail_cols: bool = False
    max_bars: int | None = None


@dataclass
class Strategy:
    key: str
    name: str
    family: str                    # "Ichimoku" | "Price Action"
    tagline: str
    sides: tuple
    prepare: Callable[[pd.DataFrame], pd.DataFrame]
    gates: dict                    # {"LONG": [(label, col), ...], "SHORT": ...}
    exit: ExitSpec
    rules_md: str
    min_bars: int = 320


# ─── Screener (latest closed bar) ────────────────────────────────────────────
def scan_latest(strat: Strategy, ticker: str, prepped: pd.DataFrame,
                sides: tuple) -> list[dict]:
    """Gate matrix + status for the last closed bar of one ticker."""
    rows = []
    if len(prepped) < strat.min_bars:
        return rows
    row = prepped.iloc[-1]
    date = prepped.index[-1]
    for side in sides:
        if side not in strat.sides:
            continue
        gates = strat.gates[side]
        vals = []
        for label, col in gates:
            v = row.get(col, False)
            vals.append(bool(v) if pd.notna(v) else False)
        passed, total = sum(vals), len(vals)
        near_min = total - 2 if total >= 5 else total - 1
        if passed == total:
            status = "TRIGGERED"
        elif passed >= near_min:
            status = "NEAR"
        else:
            continue
        stop_col = "long_stop" if side == "LONG" else "short_stop"
        stop = float(row.get(stop_col, np.nan))
        close = float(row["Close"])
        risk_pct = abs(close - stop) / close * 100 if np.isfinite(stop) and close else np.nan
        rows.append({
            "Ticker": ticker,
            "Side": "🟢 LONG" if side == "LONG" else "🔴 SHORT",
            "Status": status,
            "Date": date.date().isoformat() if hasattr(date, "date") else str(date),
            "Close": round(close, 2),
            "Stop": round(stop, 2) if np.isfinite(stop) else np.nan,
            "Risk %": round(risk_pct, 1) if np.isfinite(risk_pct) else np.nan,
            "Passed": f"{passed}/{total}",
            "_passed": passed, "_total": total,
            **{label: ("✅" if v else "—") for (label, _), v in zip(gates, vals)},
        })
    return rows


# ─── Event-driven portfolio backtest ─────────────────────────────────────────
def _commission(shares: int) -> float:
    return max(COMM_MIN, shares * COMM_PER_SHARE)


def _target_levels(exit: ExitSpec, entry: float, risk: float, side: str) -> list[dict]:
    sgn = 1.0 if side == "LONG" else -1.0
    out = []
    for kind, val, frac in exit.targets:
        level = entry + sgn * val * risk if kind == "r" else entry * (1 + sgn * val)
        out.append({"level": level, "frac": frac, "filled": False})
    return out


def backtest_portfolio(strat: Strategy,
                       prepped: dict[str, pd.DataFrame],
                       sides: tuple = ("LONG", "SHORT"),
                       capital: float = CAPITAL,
                       per_trade: float = PER_TRADE,
                       max_positions: int = MAX_POSITIONS,
                       progress: Callable | None = None
                       ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """prepped: {ticker: prepare()'d daily frame}. Returns (trades, equity, summary)."""
    exit_spec = strat.exit
    sides = tuple(s for s in sides if s in strat.sides)
    usable = {t: d for t, d in prepped.items() if len(d) >= strat.min_bars}

    all_dates = sorted(set().union(*[set(d.index) for d in usable.values()])) \
        if usable else []
    cash = capital
    positions: dict[str, dict] = {}
    pending: list[dict] = []
    trades: list[dict] = []
    equity_rows: list[dict] = []
    last_date = all_dates[-1] if all_dates else None

    def close_leg(tkr: str, p: dict, px: float, dt, reason: str, shares: int):
        nonlocal cash
        comm = _commission(shares)
        cash -= comm
        cash += shares * px if p["side"] == "LONG" else -shares * px
        p["legs"].append({"price": px, "date": dt, "reason": reason, "shares": shares})
        p["shares"] -= shares

    def finalize(tkr: str, p: dict, dt):
        legs = p["legs"]
        tot = p["shares_init"]
        avg_exit = sum(l["price"] * l["shares"] for l in legs) / tot
        sgn = 1.0 if p["side"] == "LONG" else -1.0
        gross = sgn * sum((l["price"] - p["entry"]) * l["shares"] for l in legs)
        comm_total = _commission(tot) + sum(_commission(l["shares"]) for l in legs)
        net = gross - comm_total
        risk = p["risk"] * tot
        trades.append({
            "ticker": tkr, "side": p["side"], "strategy": strat.key,
            "signal_date": p["signal_date"].date().isoformat(),
            "entry_date": p["entry_date"].date().isoformat(),
            "exit_date": dt.date().isoformat(),
            "entry_price": round(p["entry"], 4),
            "exit_price": round(avg_exit, 4),
            "shares": tot, "stop": round(p["stop0"], 4),
            "net_pnl": round(net, 2),
            "r_multiple": round(net / risk, 3) if risk > 0 else np.nan,
            "exit_reason": "+".join(dict.fromkeys(l["reason"] for l in legs)),
            "bars_held": p["bars"],
        })
        del positions[tkr]

    for di, date in enumerate(all_dates):
        # 1 ── fill pending entries at today's open ───────────────────────────
        still = []
        for sig in pending:
            tkr = sig["ticker"]
            d = usable[tkr]
            if date not in d.index:
                still.append(sig)               # halted today -> retry
                continue
            if tkr in positions or len(positions) >= max_positions:
                continue
            o = float(d.loc[date, "Open"])
            if not np.isfinite(o) or o <= 0:
                continue
            shares = int(per_trade // o)
            if shares < 1:
                continue
            stop = (o * (1 - exit_spec.stop_pct) if sig["side"] == "LONG"
                    else o * (1 + exit_spec.stop_pct)) \
                if exit_spec.stop_pct is not None else sig["stop"]
            risk = (o - stop) if sig["side"] == "LONG" else (stop - o)
            if not np.isfinite(risk) or risk <= 0:
                continue
            cost, comm = shares * o, _commission(shares)
            if sig["side"] == "LONG" and cash < cost + comm:
                continue
            cash -= comm
            cash += -cost if sig["side"] == "LONG" else cost
            positions[tkr] = {
                "side": sig["side"], "entry": o, "shares": shares,
                "shares_init": shares, "stop": stop, "stop0": stop, "risk": risk,
                "targets": _target_levels(exit_spec, o, risk, sig["side"]),
                "signal_date": sig["signal_date"], "entry_date": date,
                "bars": 0, "exit_flag": None, "legs": [],
            }
        pending = still

        # 2 ── manage open positions on this bar ──────────────────────────────
        for tkr in list(positions):
            d = usable[tkr]
            if date not in d.index:
                continue
            p = positions[tkr]
            row = d.loc[date]
            o, hi, lo, cl = (float(row["Open"]), float(row["High"]),
                             float(row["Low"]), float(row["Close"]))
            p["bars"] += 1
            long = p["side"] == "LONG"

            # 2a. queued rule/time exit fires at the open
            if p["exit_flag"]:
                close_leg(tkr, p, o, date, p["exit_flag"], p["shares"])
                finalize(tkr, p, date)
                continue

            # 2b. hard stop — conservative, resolves before targets
            stopped = False
            if long:
                if o <= p["stop"]:
                    close_leg(tkr, p, o, date, "HARD_STOP", p["shares"]); stopped = True
                elif lo <= p["stop"]:
                    close_leg(tkr, p, p["stop"], date, "HARD_STOP", p["shares"]); stopped = True
            else:
                if o >= p["stop"]:
                    close_leg(tkr, p, o, date, "HARD_STOP", p["shares"]); stopped = True
                elif hi >= p["stop"]:
                    close_leg(tkr, p, p["stop"], date, "HARD_STOP", p["shares"]); stopped = True
            if stopped:
                finalize(tkr, p, date)
                continue

            # 2c. profit targets, in order
            for ti, tgt in enumerate(p["targets"]):
                if tgt["filled"]:
                    continue
                hit = hi >= tgt["level"] if long else lo <= tgt["level"]
                if not hit:
                    break
                sell = p["shares"] if tgt["frac"] >= 0.999 \
                    else max(1, int(round(p["shares"] * tgt["frac"])))
                sell = min(sell, p["shares"])
                close_leg(tkr, p, tgt["level"], date, f"TARGET{ti + 1}", sell)
                tgt["filled"] = True
                if exit_spec.breakeven_after is not None and ti == exit_spec.breakeven_after:
                    p["stop"] = max(p["stop"], p["entry"]) if long \
                        else min(p["stop"], p["entry"])
                if p["shares"] <= 0:
                    break
            if p["shares"] <= 0:
                finalize(tkr, p, date)
                continue

            # 2d. trailing stop ratchets on the close (applies from next bar)
            if exit_spec.trail_cols:
                tcol = "long_trail" if long else "short_trail"
                tv = row.get(tcol, np.nan)
                if pd.notna(tv):
                    p["stop"] = max(p["stop"], float(tv)) if long \
                        else min(p["stop"], float(tv))

            # 2e. rule exit / time stop -> queue exit at NEXT open
            if exit_spec.rule_exit:
                ecol = "long_exit" if long else "short_exit"
                ev = row.get(ecol, False)
                if pd.notna(ev) and bool(ev):
                    p["exit_flag"] = exit_spec.rule_label
            if (p["exit_flag"] is None and exit_spec.max_bars is not None
                    and p["bars"] >= exit_spec.max_bars):
                p["exit_flag"] = "TIME_STOP"

            # end-of-data liquidation so every trade is booked
            if date == last_date and p["shares"] > 0:
                close_leg(tkr, p, cl, date, "OPEN_END", p["shares"])
                finalize(tkr, p, date)

        # 3 ── new signals on today's close -> fill tomorrow ──────────────────
        if date != last_date:
            for tkr, d in usable.items():
                if date not in d.index or tkr in positions:
                    continue
                row = d.loc[date]
                for side in sides:
                    scol = "long_signal" if side == "LONG" else "short_signal"
                    stcol = "long_stop" if side == "LONG" else "short_stop"
                    sv = row.get(scol, False)
                    if pd.notna(sv) and bool(sv):
                        stop = float(row.get(stcol, np.nan))
                        if exit_spec.stop_pct is None and not np.isfinite(stop):
                            continue
                        pending.append({"ticker": tkr, "side": side,
                                        "stop": stop, "signal_date": date})
                        break

        # 4 ── mark-to-market ─────────────────────────────────────────────────
        mtm = cash
        for tkr, p in positions.items():
            d = usable[tkr]
            px = float(d.loc[date, "Close"]) if date in d.index \
                else float(d["Close"].asof(date))
            mtm += p["shares"] * px if p["side"] == "LONG" else -p["shares"] * px
        equity_rows.append({"date": date, "equity": mtm,
                            "open_positions": len(positions)})
        if progress:
            progress((di + 1) / max(1, len(all_dates)))

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows).set_index("date") if equity_rows \
        else pd.DataFrame(columns=["equity", "open_positions"])
    return trades_df, equity_df, summarize(trades_df, equity_df, capital)


def summarize(trades: pd.DataFrame, equity: pd.DataFrame, capital: float) -> dict:
    s = {"trades": len(trades)}
    if len(equity):
        eq = equity["equity"]
        ret = eq.pct_change().dropna()
        yrs = max(1e-9, (eq.index[-1] - eq.index[0]).total_seconds()
                  / (365.25 * 86400))
        # bars per year straight from the data → correct annualization on
        # 1h / 4h / 1d alike (≈252 for daily, ≈1638 for 1h RTH, ≈410 for 4h)
        bars_per_year = max(1.0, (len(eq) - 1) / yrs)
        s["final_equity"] = float(eq.iloc[-1])
        s["total_return"] = float(eq.iloc[-1] / capital - 1)
        s["cagr"] = float((max(eq.iloc[-1], 1e-9) / capital) ** (1 / yrs) - 1) \
            if yrs > 0.05 else None
        s["sharpe"] = float(ret.mean() / ret.std() * np.sqrt(bars_per_year)) \
            if len(ret) > 1 and ret.std() > 0 else None
        peak = eq.cummax()
        s["max_dd"] = float(((peak - eq) / peak).max())
    if len(trades):
        wins = trades[trades["net_pnl"] > 0]
        losses = trades[trades["net_pnl"] <= 0]
        gw, gl = wins["net_pnl"].sum(), -losses["net_pnl"].sum()
        s["net_pnl"] = float(trades["net_pnl"].sum())
        s["win_rate"] = len(wins) / len(trades)
        s["profit_factor"] = float(gw / gl) if gl > 0 else float("inf")
        s["expectancy"] = float(trades["net_pnl"].mean())
        s["expectancy_r"] = float(trades["r_multiple"].dropna().mean()) \
            if trades["r_multiple"].notna().any() else None
        s["avg_bars"] = float(trades["bars_held"].mean())
    return s
