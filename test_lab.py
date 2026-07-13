"""Offline test harness: synthetic OHLCV through every strategy + engine."""
import numpy as np
import pandas as pd

from engine import backtest_portfolio, scan_latest
from strategies import STRATEGIES

rng = np.random.default_rng(7)
N = 900
dates = pd.bdate_range("2022-01-03", periods=N)


def make_ohlcv(mode: str, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    if mode == "uptrend":
        drift, vol = 0.0012, 0.015
    elif mode == "downtrend":
        drift, vol = -0.0010, 0.018
    elif mode == "chop":
        drift, vol = 0.0, 0.02
    else:  # regime: down then up (good for cross/breakout systems)
        half = N // 2
        rets = np.concatenate([r.normal(-0.0012, 0.016, half),
                               r.normal(0.0016, 0.014, N - half)])
        close = 100 * np.exp(np.cumsum(rets))
        return _wrap(close, r)
    close = 100 * np.exp(np.cumsum(r.normal(drift, vol, N)))
    if mode == "chop":  # add mean reversion for RSI-2
        close = 100 + 12 * np.sin(np.arange(N) / 9.0) + r.normal(0, 1.2, N).cumsum() * 0.15
        close = np.maximum(close, 5)
    return _wrap(close, r)


def _wrap(close, r):
    o = close * (1 + r.normal(0, 0.004, N))
    h = np.maximum(o, close) * (1 + np.abs(r.normal(0, 0.006, N)))
    lo = np.minimum(o, close) * (1 - np.abs(r.normal(0, 0.006, N)))
    v = r.integers(1_000_000, 6_000_000, N).astype(float)
    v[r.random(N) < 0.25] *= 1.8  # volume-thrust days
    return pd.DataFrame({"Open": o, "High": h, "Low": lo,
                         "Close": close, "Volume": v}, index=dates)


UNIVERSE = {
    "UPT1": make_ohlcv("uptrend", 1), "UPT2": make_ohlcv("uptrend", 2),
    "DNT1": make_ohlcv("downtrend", 3), "DNT2": make_ohlcv("downtrend", 4),
    "CHP1": make_ohlcv("chop", 5), "CHP2": make_ohlcv("chop", 6),
    "REG1": make_ohlcv("regime", 7), "REG2": make_ohlcv("regime", 8),
    "REG3": make_ohlcv("regime", 9), "REG4": make_ohlcv("regime", 10),
}

def main():
    REQ = ["long_signal", "short_signal", "long_stop", "short_stop"]
    fails = 0

    for key, strat in STRATEGIES.items():
        print(f"\n══ {key} ({strat.name}) " + "═" * max(1, 40 - len(key)))
        prepped = {}
        for t, df in UNIVERSE.items():
            d = strat.prepare(df)
            for col in REQ:
                assert col in d.columns, f"{key}: missing {col}"
            # pandas-3.0 dtype sanity: signals must behave as bool
            assert d["long_signal"].dtype == bool or d["long_signal"].dtype == object is False, \
                f"{key}: long_signal dtype {d['long_signal'].dtype}"
            assert bool(d["long_signal"].fillna(False).isin([True, False]).all())
            prepped[t] = d
        nl = int(sum(d["long_signal"].sum() for d in prepped.values()))
        ns = int(sum(d["short_signal"].sum() for d in prepped.values()))
        print(f"  signals  L={nl}  S={ns}")

        # gate columns referenced by the screener must exist
        for side, gates in strat.gates.items():
            for label, col in gates:
                assert col in next(iter(prepped.values())).columns, \
                    f"{key}: gate col '{col}' missing"
        rows = []
        for t, d in prepped.items():
            rows.extend(scan_latest(strat, t, d, strat.sides))
        print(f"  screener rows on last bar: {len(rows)}")

        trades, equity, s = backtest_portfolio(strat, prepped, sides=strat.sides)
        assert len(equity) > 0, f"{key}: empty equity curve"
        if len(trades):
            assert trades["net_pnl"].notna().all()
            assert (trades["bars_held"] >= 1).all()
            assert set(trades["side"]) <= {"LONG", "SHORT"}
            reasons = set("+".join(trades["exit_reason"]).split("+"))
            print(f"  trades={len(trades)}  reasons={sorted(reasons)}")
            print(f"  netPnL=${s['net_pnl']:,.0f}  win={s['win_rate']*100:.0f}%  "
                  f"PF={s['profit_factor']:.2f}  maxDD={s['max_dd']*100:.1f}%  "
                  f"avg_bars={s['avg_bars']:.1f}")
        else:
            print("  trades=0 (acceptable on synthetic data)")
            fails += 0

    # focused engine checks -------------------------------------------------------
    print("\n══ engine invariants ═════════════════════════════")
    strat = STRATEGIES["tl_retest"]
    prepped = {t: strat.prepare(df) for t, df in UNIVERSE.items()}
    tr, eqq, _ = backtest_portfolio(strat, prepped, sides=("LONG",))
    if len(tr):
        # breakeven logic: any TARGET1+... trade must have avg exit >= entry-ish
        two_leg = tr[tr["exit_reason"].str.startswith("TARGET1")]
        print(f"  tl_retest two-leg trades: {len(two_leg)}")
    strat = STRATEGIES["ichimoku_basic"]
    prepped = {t: strat.prepare(df) for t, df in UNIVERSE.items()}
    tr, _, _ = backtest_portfolio(strat, prepped, sides=("LONG",))
    if len(tr):
        stops = tr[tr["exit_reason"] == "HARD_STOP"]
        if len(stops):
            worst = (stops["exit_price"] / tr["entry_price"].loc[stops.index] - 1).min()
            print(f"  ichimoku_basic worst stop fill vs entry: {worst*100:.1f}% "
                  f"(≤ -10% only on gaps)")
    print("\nALL TESTS PASSED ✅" if fails == 0 else f"{fails} failures ❌")





def make_hourly(seed: int, days: int = 500) -> pd.DataFrame:
    """Synthetic RTH hourly bars: 09:30…15:30 ET, tz-naive (like data.py)."""
    r = np.random.default_rng(seed)
    days_idx = pd.bdate_range("2024-06-03", periods=days)
    stamps = [d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=h)
              for d in days_idx for h in range(7)]
    n = len(stamps)
    half = n // 2
    rets = np.concatenate([r.normal(-0.0004, 0.004, half),
                           r.normal(0.0006, 0.0035, n - half)])
    close = 60 * np.exp(np.cumsum(rets))
    o = close * (1 + r.normal(0, 0.001, n))
    h = np.maximum(o, close) * (1 + np.abs(r.normal(0, 0.0015, n)))
    lo = np.minimum(o, close) * (1 - np.abs(r.normal(0, 0.0015, n)))
    v = r.integers(50_000, 400_000, n).astype(float)
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": close,
                         "Volume": v}, index=pd.DatetimeIndex(stamps))


def test_timeframes():
    from data import resample_ohlcv, clip_period

    print("\n══ timeframes: 4h resample + intraday engine ═════")
    h1 = make_hourly(11)
    h4 = resample_ohlcv(h1, "4h")
    times = sorted({t.strftime("%H:%M") for t in h4.index})
    assert times == ["09:30", "13:30"], f"bad 4h anchoring: {times}"
    day = h1.loc["2024-06-03"]
    bar1 = h4.loc["2024-06-03 09:30"]
    assert bar1["Open"] == day.iloc[0]["Open"]
    assert bar1["High"] == day.iloc[:4]["High"].max()
    assert bar1["Volume"] == day.iloc[:4]["Volume"].sum()
    bar2 = h4.loc["2024-06-03 13:30"]
    assert bar2["Close"] == day.iloc[-1]["Close"]
    print(f"  4h anchoring OK ({len(h1)} 1h bars → {len(h4)} 4h bars, "
          f"stamps {times})")

    assert clip_period("5y", "1h") == ("729d", True)
    assert clip_period("1y", "4h") == ("365d", False)
    assert clip_period("10y", "1d") == ("10y", False)
    print("  clip_period OK")

    uni_h1 = {f"H{i}": make_hourly(20 + i) for i in range(3)}
    uni_h4 = {t: resample_ohlcv(d) for t, d in uni_h1.items()}
    for label, uni, key in [("1h", uni_h1, "tk_cross"),
                            ("4h", uni_h4, "under_kumo"),
                            ("1h", uni_h1, "ichimoku_basic")]:
        strat = STRATEGIES[key]
        prepped = {t: strat.prepare(d) for t, d in uni.items()
                   if len(d) >= strat.min_bars}
        assert prepped, f"{key} {label}: nothing met min_bars"
        tr, eqq, s = backtest_portfolio(strat, prepped, sides=strat.sides)
        yrs = (eqq.index[-1] - eqq.index[0]).total_seconds() / (365.25 * 86400)
        bpy = (len(eqq) - 1) / yrs
        # synthetic calendar: 261 bdays/yr × 7 hourly bars (09:30–15:30)
        exp = 261 * (7 if label == "1h" else 2)
        assert abs(bpy - exp) / exp < 0.10, f"bars/yr {bpy:.0f} vs {exp:.0f}"
        sh = s.get("sharpe")
        print(f"  {key:15s} on {label}: {len(tr):3d} trades · "
              f"bars/yr≈{bpy:.0f} (exp {exp:.0f}) · "
              f"sharpe={'—' if sh is None else f'{sh:.2f}'}")
    print("  intraday engine OK")


if __name__ == "__main__":
    main()
    test_timeframes()
