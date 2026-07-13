# 🌊 Shiomega Strategy Lab

Multi-strategy backtesting, screening and comparison dashboard for daily
equities — nine Ichimoku and price-action systems, one shared event-driven
portfolio engine, deployable straight to **Streamlit Community Cloud** from
GitHub.

Pick a strategy from the sidebar **dropdown**; the tabs give you a live
**Screener** (gate matrix on the last closed bar), a full portfolio
**Backtest**, the **Trades** log, a **Compare-all** league table, and the
**Rules** of the selected system.

## Strategies

| Key | Strategy | Family | Sides | Exit style |
|---|---|---|---|---|
| `shiomega` | Shiomega Daily 潮目 | ☁️ Ichimoku | L/S | Kijun trail |
| `tk_cross` | TK Cross + Chikou | ☁️ Ichimoku | L/S | 50% @1R + Kijun trail |
| `ichimoku_basic` | Ichimoku Basic Backtest | ☁️ Ichimoku | L | −10% SL / +10/+20/+25% ladder |
| `under_kumo` | Under Kumo + Weekly HTF | ☁️ Ichimoku | L/S | 50% @1R + Kijun trail |
| `tl_retest` | Trendline Break & Retest | 📐 Price Action | L | 50% @1.5R→BE, rest @3R |
| `donchian55` | Donchian 55 Trend | 📐 Price Action | L/S | 20-bar channel exit |
| `golden_pullback` | Golden Pullback | 📐 Price Action | L | 50% @1R + SMA50 break |
| `rsi2` | RSI-2 Snapback | 📐 Price Action | L | Close > SMA5 (15-bar time stop) |
| `high52` | 52-Week High Momentum | 📐 Price Action | L | Chandelier trail + SMA50 break |

`shiomega`, `tk_cross`, `ichimoku_basic`, `under_kumo` and `tl_retest` are ports
of your existing scripts (`shiomega_engine.py`, `ichimoku_dashboard` v6,
`Ichimoku_basic_backtest`, `Price_action_w_retest` v5); the other four are
well-documented benchmark systems added for diversification and comparison.

## Repo layout

```
app.py              Streamlit dashboard (entry point)
engine.py           indicators + shared event-driven portfolio backtester
strategies.py       the 9 strategy definitions + registry
data.py             universe (Yahoo screener w/ fallback) + batched downloads
run_backtest.py     headless CLI (terminal / Colab / GitHub Actions)
requirements.txt
.streamlit/config.toml   dark theme
```

## Timeframes

The sidebar **Timeframe** selector switches every strategy between **1d**,
**4h** and **1h** bars:

* **1d** — Yahoo daily bars, any history window.
* **1h** — Yahoo hourly bars (regular session, ET). Yahoo caps hourly history
  at **~730 days**; longer windows are clipped automatically.
* **4h** — Yahoo has no native 4h interval, so 1h bars are resampled into
  session-anchored 4h bars (**09:30** and **13:30** ET), the same approach as
  the Kumo Thrust / TK Cross intraday ports.

All lookbacks are **bar-based** (Ichimoku 9/26/52, SMA200, 55-bar Donchian…),
so on intraday timeframes they compress accordingly — e.g. the "52-week high"
becomes a 252-bar high. Sharpe/CAGR annualization self-calibrates to the bar
frequency. For 4h give the app **≥ 2y** so slower strategies have the ~320 bars
they need.

## Run locally

```bash
pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **GitHub repo** (public or private).
2. Go to **share.streamlit.io** → *Create app* → pick the repo, branch `main`,
   main file **`app.py`**.
3. Deploy. Requirements install automatically from `requirements.txt`; the
   dark theme comes from `.streamlit/config.toml`.

> Yahoo throttles heavy traffic from shared cloud IPs. The **Built-in mega
> caps** universe with ≤150 tickers and 3y history is the reliable setting on
> Community Cloud; the **Yahoo live screener** option works best locally.

## Headless CLI (Colab-friendly)

```bash
python3 run_backtest.py --list
python3 run_backtest.py --strategy shiomega --period 3y --direction both
python3 run_backtest.py --strategy tl_retest --tickers AAPL,MSFT,NVDA --period 5y --out trades.csv
python3 run_backtest.py --strategy tk_cross --timeframe 4h --period 2y --direction both
```

## Shared execution model

Every strategy runs through the same engine so results are comparable:

* Signals evaluate on the **close of bar i** → entry at the **open of bar
  i+1** (no look-ahead anywhere).
* Hard stops are **intrabar and conservative** — a gap through the stop fills
  at the open, otherwise at the stop; on any bar the stop resolves **before**
  profit targets.
* Profit targets fill intrabar; rule exits (Kijun trail, channel break, MA
  cross-back…) evaluate on the close and exit at the **next open**; trailing
  stops ratchet on completed closes.
* One position per underlier, capped open positions, **$0.005/share**
  commission ($1 min) per side; open positions at the end of data are
  liquidated at the final close (`OPEN_END`).
* $100K capital / $5K per position / 20 max positions by default — all
  adjustable in the sidebar.

### Deltas vs. the original scripts (deliberate, for comparability)

* The v6 dashboard's pre-partial stop was **close-based**; here every hard
  stop is intrabar-conservative (slightly stricter).
* `Price_action_w_retest` v5 exited on daily closes; here the 1.5R/3R legs
  fill intrabar with the stop resolving first (stricter on adverse bars).
* `ichimoku_basic` keeps your exact gates and ladder; the only addition is
  that the cloud cross must be **fresh** (previous bar ≤ cloud) so the entry is
  the breakout event rather than re-firing on every bar above the cloud.
* pandas 3.0-safe throughout: boolean shifts always use
  `shift(..., fill_value=False)` / `astype(bool)` (the object-dtype trap).

## Disclaimer

Research tooling only — not investment advice. Backtests ignore slippage,
borrow costs, dividends on shorts, and survivorship bias in the universe.
