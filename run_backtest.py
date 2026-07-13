"""
CLI runner — quick headless backtests (Colab / terminal / GitHub Actions).

Examples:
  python3 run_backtest.py --strategy shiomega --preset fallback --period 3y
  python3 run_backtest.py --strategy tl_retest --tickers AAPL,MSFT,NVDA --period 5y
  python3 run_backtest.py --list
"""
from __future__ import annotations

import argparse

from data import FALLBACK_UNIVERSE, clip_period, download_history
from engine import backtest_portfolio
from strategies import STRATEGIES


def main():
    ap = argparse.ArgumentParser(description="Shiomega Strategy Lab — CLI")
    ap.add_argument("--strategy", default="shiomega",
                    choices=list(STRATEGIES.keys()))
    ap.add_argument("--tickers", default=None,
                    help="Comma-separated tickers (overrides --preset)")
    ap.add_argument("--preset", default="fallback", choices=["fallback"],
                    help="Built-in universe")
    ap.add_argument("--top", type=int, default=100,
                    help="Top-N of the preset by market cap")
    ap.add_argument("--period", default="3y",
                    choices=["6mo", "1y", "2y", "3y", "5y", "10y"])
    ap.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h"],
                    help="4h is resampled from 1h; Yahoo caps intraday at ~730d")
    ap.add_argument("--direction", default="both",
                    choices=["long", "short", "both"])
    ap.add_argument("--out", default=None, help="Trades CSV path")
    ap.add_argument("--list", action="store_true",
                    help="List strategies and exit")
    args = ap.parse_args()

    if args.list:
        for k, s in STRATEGIES.items():
            print(f"{k:16s} {s.family:12s} {'/'.join(s.sides):11s} {s.name}")
        return

    strat = STRATEGIES[args.strategy]
    sides = {"long": ("LONG",), "short": ("SHORT",),
             "both": ("LONG", "SHORT")}[args.direction]
    sides = tuple(s for s in sides if s in strat.sides) or strat.sides

    if args.tickers:
        tickers = tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip())
    else:
        tickers = tuple(t for t, _, _ in FALLBACK_UNIVERSE[: args.top])

    period, clipped = clip_period(args.period, args.timeframe)
    if clipped:
        print(f"✂ intraday history capped at ~730 days — using {period}")
    print(f"⇣ downloading {len(tickers)} tickers · {period} · {args.timeframe} bars …")
    pm = download_history(tickers, period, args.timeframe)
    print(f"✓ {len(pm)} tickers with data · preparing {strat.name} …")
    prepped = {t: strat.prepare(d) for t, d in pm.items()
               if len(d) >= strat.min_bars}
    trades, equity, s = backtest_portfolio(strat, prepped, sides=sides)

    div = "─" * 60
    print(f"\n{div}\n  {strat.name}  ·  {'/'.join(sides)}  ·  {args.timeframe}\n{div}")
    def pct(x): return "—" if x is None else f"{x*100:.1f}%"
    print(f"  Trades          : {s.get('trades', 0)}")
    print(f"  Net P&L         : ${s.get('net_pnl', 0):,.0f}")
    print(f"  Total return    : {pct(s.get('total_return'))}")
    print(f"  CAGR            : {pct(s.get('cagr'))}")
    sh = s.get("sharpe")
    print(f"  Sharpe          : {'—' if sh is None else f'{sh:.2f}'}")
    print(f"  Max drawdown    : {pct(s.get('max_dd'))}")
    print(f"  Win rate        : {pct(s.get('win_rate'))}")
    pf = s.get("profit_factor")
    print(f"  Profit factor   : {'—' if pf is None else f'{pf:.2f}'}")
    print(f"  Expectancy      : ${s.get('expectancy', 0):,.0f} "
          f"({'—' if s.get('expectancy_r') is None else f'{s['expectancy_r']:.2f}R'})")
    print(f"  Avg bars held   : {'—' if s.get('avg_bars') is None else f'{s['avg_bars']:.1f}'}")
    print(div)
    if args.out and len(trades):
        trades.to_csv(args.out, index=False)
        print(f"  trades → {args.out}")


if __name__ == "__main__":
    main()
