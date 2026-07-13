"""
🌊 Shiomega Strategy Lab — multi-strategy backtest & screening dashboard.

Run locally:      python3 -m streamlit run app.py
Deploy:           push this repo to GitHub -> share.streamlit.io -> app.py

Pick a strategy from the sidebar dropdown; every strategy runs through the
same event-driven portfolio engine (next-open fills, conservative intrabar
stops, $0.005/share commission, one position per underlier).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import backtest_portfolio, scan_latest, summarize
from strategies import STRATEGIES, strategy_label
import data as data_mod

UP, DOWN, INK = "#2dd4a7", "#f26d6d", "#8ea2c9"

# ─── Page ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Shiomega Strategy Lab", page_icon="🌊",
                   layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.1rem;}
  [data-testid="stMetric"] {
      background: rgba(28, 33, 48, 0.55);
      border: 1px solid rgba(120, 140, 190, 0.25);
      border-radius: 10px; padding: 10px 14px;
  }
  [data-testid="stMetricLabel"] {opacity: .8;}
  div[data-baseweb="tab-list"] {gap: 6px;}
</style>
""", unsafe_allow_html=True)


# ─── Cached data helpers ──────────────────────────────────────────────────────
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_universe(exchanges: tuple, min_cap: int, max_tickers: int,
                    use_live: bool):
    return data_mod.fetch_universe(exchanges, min_cap, max_tickers, use_live)


def get_prepped(strat_key: str) -> dict[str, pd.DataFrame]:
    """Prepare (indicator + signal columns) each ticker once per data load."""
    cache = st.session_state.setdefault("prepped", {})
    key = (st.session_state["data_key"], strat_key)
    if key not in cache:
        strat = STRATEGIES[strat_key]
        pm = st.session_state["price_map"]
        out, bad = {}, 0
        prog = st.progress(0.0, text=f"Computing {strat.name} signals …")
        for i, (t, df) in enumerate(pm.items()):
            try:
                if len(df) >= strat.min_bars:
                    out[t] = strat.prepare(df)
            except Exception:
                bad += 1
            prog.progress((i + 1) / len(pm))
        prog.empty()
        cache[key] = out
        if bad:
            st.toast(f"{bad} tickers skipped ({strat.name}).", icon="⚠️")
        if not out:
            st.warning(f"No ticker has the ≥ {strat.min_bars} bars this "
                       f"strategy needs on the loaded timeframe — load a "
                       f"longer history window (2y covers 1h and 4h).")
    return cache[key]


def get_backtest(strat_key: str, sides: tuple, capital: float,
                 per_trade: float, max_pos: int):
    cache = st.session_state.setdefault("bt", {})
    key = (st.session_state["data_key"], strat_key, sides,
           capital, per_trade, max_pos)
    if key not in cache:
        strat = STRATEGIES[strat_key]
        prepped = get_prepped(strat_key)
        prog = st.progress(0.0, text=f"Backtesting {strat.name} …")
        trades, equity, summary = backtest_portfolio(
            strat, prepped, sides=sides, capital=capital,
            per_trade=per_trade, max_positions=max_pos,
            progress=lambda f: prog.progress(f))
        prog.empty()
        cache[key] = (trades, equity, summary)
    return cache[key]


def fmt_pct(x, digits=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{digits}f}%"


def fmt_num(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


# ─── Sidebar · strategy dropdown ─────────────────────────────────────────────
st.sidebar.title("🌊 Shiomega Strategy Lab")
st.sidebar.caption("潮目が変わる — one engine, every strategy")

strat_key = st.sidebar.selectbox(
    "🎯 Strategy", options=list(STRATEGIES.keys()),
    format_func=strategy_label, index=0,
    help="Every strategy runs through the same portfolio engine, so results "
         "are directly comparable.")
strat = STRATEGIES[strat_key]
st.sidebar.caption(strat.tagline)

if len(strat.sides) > 1:
    dir_choice = st.sidebar.radio("Direction", ["Long", "Short", "Both"],
                                  index=2, horizontal=True)
else:
    dir_choice = "Long"
    st.sidebar.radio("Direction", ["Long"], index=0, horizontal=True,
                     disabled=True, help="This strategy is long-only.")
SIDES = {"Long": ("LONG",), "Short": ("SHORT",),
         "Both": ("LONG", "SHORT")}[dir_choice]
SIDES = tuple(s for s in SIDES if s in strat.sides) or strat.sides

st.sidebar.divider()

# ─── Sidebar · data & portfolio form ─────────────────────────────────────────
with st.sidebar.form("data_form"):
    st.markdown("**📥 Universe & data**")
    source = st.selectbox("Universe source",
                          ["Built-in mega caps (fast)",
                           "Yahoo live screener",
                           "Custom tickers"])
    exchanges = st.multiselect("Exchanges", ["NYSE", "NASDAQ", "TSX"],
                               default=["NYSE", "NASDAQ", "TSX"])
    min_cap = st.slider("Min market cap ($B)", 5, 200, 50, step=5)
    max_tickers = st.slider("Universe size (top-N by cap)", 25, 400, 100,
                            step=25)
    custom = st.text_area("Custom tickers (comma / space separated)",
                          "AAPL, MSFT, NVDA, AMZN, META, GOOGL, TSLA, "
                          "JPM, SHOP.TO, RY.TO",
                          help="Used only when source = Custom tickers.")
    tf = st.selectbox("Timeframe", ["1d", "4h", "1h"],
                      help="4h is resampled from Yahoo 1h bars "
                           "(session-anchored 09:30 / 13:30 ET). Yahoo caps "
                           "intraday history at ~730 days.")
    period = st.select_slider("History window",
                              ["6mo", "1y", "2y", "3y", "5y", "10y"],
                              value="3y",
                              help="On 1h / 4h anything above 2y is clipped "
                                   "to Yahoo's ~730-day intraday cap.")
    st.markdown("**💼 Portfolio**")
    c1, c2 = st.columns(2)
    capital = c1.number_input("Capital $", 10_000, 10_000_000, 100_000,
                              step=10_000)
    per_trade = c2.number_input("Per trade $", 500, 100_000, 5_000, step=500)
    max_pos = st.slider("Max open positions", 5, 50, 20)
    run = st.form_submit_button("▶ Load data", width="stretch",
                                type="primary")

if run:
    if not exchanges and source != "Custom tickers":
        st.sidebar.error("Pick at least one exchange.")
        st.stop()
    with st.spinner("Building universe …"):
        if source == "Custom tickers":
            tks = tuple(dict.fromkeys(
                t.strip().upper() for t in custom.replace(",", " ").split()
                if t.strip()))
            uni = pd.DataFrame({"ticker": tks})
            uni_src = "custom list"
        else:
            uni, uni_src = cached_universe(tuple(sorted(exchanges)), min_cap,
                                           max_tickers,
                                           source == "Yahoo live screener")
            tks = tuple(uni["ticker"])
    if not len(tks):
        st.sidebar.error("No tickers matched — loosen the filters.")
        st.stop()
    eff_period, clipped = data_mod.clip_period(period, tf)
    if clipped:
        st.toast(f"{tf} history capped at ~730 days by Yahoo — "
                 f"loading {eff_period}.", icon="✂️")
    prog = st.progress(0.0,
                       text=f"Downloading {len(tks)} tickers · {eff_period} · {tf} bars …")
    price_map = data_mod.download_history(tks, eff_period, tf,
                                          progress=lambda f: prog.progress(f))
    prog.empty()
    if not price_map:
        st.error("No price data came back — Yahoo may be throttling. "
                 "Try again in a minute or shrink the universe.")
        st.stop()
    last_dt = max(d.index[-1] for d in price_map.values())
    st.session_state["price_map"] = price_map
    st.session_state["universe"] = uni
    st.session_state["timeframe"] = tf
    st.session_state["data_key"] = (uni_src, period, tf, len(price_map),
                                    str(last_dt.date()))
    st.session_state["prepped"] = {}
    st.session_state["bt"] = {}
    st.session_state["compare"] = {}

# ─── Welcome state ────────────────────────────────────────────────────────────
if "price_map" not in st.session_state:
    st.title("🌊 Shiomega Strategy Lab")
    st.markdown(
        "Nine Ichimoku and price-action systems — including **Shiomega Daily**, "
        "**TK Cross + Chikou**, the **Kumo ladder breakout**, and the "
        "**trendline break & retest** — all running through one event-driven "
        "portfolio engine with next-open fills and conservative intrabar stops.")
    st.info("Pick a **strategy** in the sidebar, set your **universe**, then hit "
            "**▶ Load data**. Data stays cached, so switching strategies "
            "afterwards is instant.", icon="👈")
    cols = st.columns(3)
    for i, s in enumerate(STRATEGIES.values()):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{strategy_label(s.key)}**")
                sides_txt = " / ".join(s.sides).title()
                st.caption(f"{sides_txt} · {s.tagline}")
    st.divider()
    st.subheader(f"Rules — {strat.name}")
    st.markdown(strat.rules_md)
    st.stop()

price_map = st.session_state["price_map"]
last_dt = max(d.index[-1] for d in price_map.values())
st.title(f"{strategy_label(strat_key)}")
tf_loaded = st.session_state.get("timeframe", "1d")
last_lbl = last_dt.date() if tf_loaded == "1d" else last_dt.strftime("%Y-%m-%d %H:%M")
st.caption(f"{dir_choice} · {len(price_map)} tickers · **{tf_loaded}** bars through "
           f"**{last_lbl}** · ${capital:,.0f} capital · "
           f"${per_trade:,.0f}/trade · max {max_pos} positions")

tab_scr, tab_bt, tab_tr, tab_cmp, tab_rules = st.tabs(
    ["🔎 Screener", "📊 Backtest", "📋 Trades", "⚖️ Compare all", "📖 Rules"])

# ─── 🔎 Screener ──────────────────────────────────────────────────────────────
with tab_scr:
    prepped = get_prepped(strat_key)
    rows = []
    for t, d in prepped.items():
        rows.extend(scan_latest(strat, t, d, SIDES))
    trig = [r for r in rows if r["Status"] == "TRIGGERED"]
    near = [r for r in rows if r["Status"] == "NEAR"]

    c1, c2, c3 = st.columns(3)
    c1.metric("🔥 Triggered on last close", len(trig))
    c2.metric("👀 Near-setups (≤2 gates missing)", len(near))
    c3.metric("Tickers scanned", len(prepped))
    drop = ["Status", "_passed", "_total"]
    if trig:
        st.success("All gates passed on the last closed bar — candidate "
                   "entries at the **next open**:")
        st.dataframe(pd.DataFrame(trig).drop(columns=drop),
                     width="stretch", hide_index=True)
    else:
        st.info("No ticker passes every gate on the latest bar.")
    with st.expander(f"Near-setup watchlist ({len(near)})",
                     expanded=not trig and bool(near)):
        if near:
            ndf = (pd.DataFrame(near)
                   .sort_values(["_passed"], ascending=False)
                   .drop(columns=drop))
            st.dataframe(ndf, width="stretch", hide_index=True)
        else:
            st.write("Nothing close right now.")

# ─── 📊 Backtest ──────────────────────────────────────────────────────────────
with tab_bt:
    trades, equity, summ = get_backtest(strat_key, SIDES, float(capital),
                                        float(per_trade), int(max_pos))
    if not len(trades):
        st.warning("No trades for this strategy / direction on the loaded "
                   "universe. Try more history, more tickers, or Both sides.")
    else:
        m = st.columns(5)
        m[0].metric("Net P&L", f"${summ.get('net_pnl', 0):,.0f}",
                    fmt_pct(summ.get("total_return")))
        m[1].metric("CAGR", fmt_pct(summ.get("cagr")))
        m[2].metric("Sharpe (per-bar, ann.)", fmt_num(summ.get("sharpe")))
        m[3].metric("Max drawdown", fmt_pct(summ.get("max_dd")))
        m[4].metric("Trades", summ.get("trades", 0))
        m = st.columns(5)
        m[0].metric("Win rate", fmt_pct(summ.get("win_rate")))
        pf = summ.get("profit_factor")
        m[1].metric("Profit factor",
                    "∞" if pf == float("inf") else fmt_num(pf))
        m[2].metric("Expectancy / trade",
                    f"${summ.get('expectancy', 0):,.0f}")
        m[3].metric("Expectancy (R)", fmt_num(summ.get("expectancy_r"), 3))
        m[4].metric("Avg bars held", fmt_num(summ.get("avg_bars"), 1))

        if len(SIDES) > 1 and trades["side"].nunique() > 1:
            s = st.columns(2)
            for col, sd, icon in [(s[0], "LONG", "🟢"), (s[1], "SHORT", "🔴")]:
                sub = trades[trades["side"] == sd]
                if len(sub):
                    wr = (sub["net_pnl"] > 0).mean() * 100
                    col.metric(f"{icon} {sd.title()} side",
                               f"${sub['net_pnl'].sum():,.0f}",
                               f"{len(sub)} trades · {wr:.0f}% win")

        eq = equity["equity"]
        peak = eq.cummax()
        dd = (eq - peak) / peak * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Equity",
                                 line=dict(width=2, color=UP)))
        fig.add_hline(y=capital, line_dash="dot", line_color="gray")
        fig.update_layout(title="Mark-to-market equity", height=330,
                          template="plotly_dark",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fdd = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy",
                                       line=dict(color=DOWN, width=1),
                                       name="Drawdown %"))
            fdd.update_layout(title="Drawdown %", height=260,
                              template="plotly_dark",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fdd, width="stretch")
        with c2:
            mo = (trades.assign(month=pd.to_datetime(trades["exit_date"])
                                .dt.to_period("M").astype(str))
                  .groupby("month")["net_pnl"].sum().reset_index())
            fmo = go.Figure(go.Bar(x=mo["month"], y=mo["net_pnl"],
                                   marker_color=np.where(mo["net_pnl"] >= 0,
                                                         UP, DOWN)))
            fmo.update_layout(title="Realized P&L by month", height=260,
                              template="plotly_dark",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fmo, width="stretch")

        st.markdown("**Exit breakdown**")
        br = (trades.groupby(["side", "exit_reason"])["net_pnl"]
              .agg(trades="count", pnl="sum", avg_R=lambda s: np.nan)
              .reset_index())
        br["avg_R"] = (trades.groupby(["side", "exit_reason"])["r_multiple"]
                       .mean().values.round(2))
        br.columns = ["Side", "Exit path", "Trades", "P&L $", "Avg R"]
        st.dataframe(br, width="stretch", hide_index=True)

# ─── 📋 Trades ────────────────────────────────────────────────────────────────
with tab_tr:
    trades, _, _ = get_backtest(strat_key, SIDES, float(capital),
                                float(per_trade), int(max_pos))
    if not len(trades):
        st.info("Run a backtest first (📊 tab) — trades will appear here.")
    else:
        f1, f2 = st.columns([1, 3])
        side_f = f1.multiselect("Side", sorted(trades["side"].unique()),
                                default=sorted(trades["side"].unique()))
        tick_f = f2.multiselect("Tickers",
                                sorted(trades["ticker"].unique()))
        view = trades[trades["side"].isin(side_f)]
        if tick_f:
            view = view[view["ticker"].isin(tick_f)]
        st.dataframe(view.sort_values("entry_date"),
                     width="stretch", hide_index=True, height=460)
        st.download_button(
            "⬇ Download trades CSV",
            view.to_csv(index=False).encode(),
            file_name=f"{strat_key}_{st.session_state.get('timeframe','1d')}_{dir_choice.lower()}_trades.csv",
            mime="text/csv")

# ─── ⚖️ Compare all ──────────────────────────────────────────────────────────
with tab_cmp:
    st.caption("Runs **every** strategy through the identical engine on the "
               "loaded universe (direction filter applies where supported). "
               "Same data, same fills, same commissions — a fair fight.")
    ckey = (st.session_state["data_key"], SIDES, float(capital),
            float(per_trade), int(max_pos))
    store = st.session_state.setdefault("compare", {})
    if st.button("🏁 Run all strategies", type="primary") or ckey in store:
        if ckey not in store:
            rows = []
            for k, s in STRATEGIES.items():
                sides_k = tuple(x for x in SIDES if x in s.sides) or s.sides
                _, _, sm = get_backtest(k, sides_k, float(capital),
                                        float(per_trade), int(max_pos))
                rows.append({
                    "Strategy": strategy_label(k),
                    "Sides": "/".join(x[0] for x in sides_k),
                    "Trades": sm.get("trades", 0),
                    "Net P&L $": round(sm.get("net_pnl", 0.0), 0),
                    "Return %": round(100 * sm.get("total_return", 0.0), 1),
                    "CAGR %": (round(100 * sm["cagr"], 1)
                               if sm.get("cagr") is not None else np.nan),
                    "Sharpe": (round(sm["sharpe"], 2)
                               if sm.get("sharpe") is not None else np.nan),
                    "Max DD %": round(100 * sm.get("max_dd", 0.0), 1),
                    "Win %": (round(100 * sm["win_rate"], 1)
                              if sm.get("win_rate") is not None else np.nan),
                    "PF": (round(sm["profit_factor"], 2)
                           if np.isfinite(sm.get("profit_factor", np.nan))
                           else np.nan),
                    "Exp $/trade": round(sm.get("expectancy", 0.0), 0),
                    "Avg bars": (round(sm["avg_bars"], 1)
                                 if sm.get("avg_bars") is not None else np.nan),
                })
            store[ckey] = pd.DataFrame(rows).sort_values(
                "Return %", ascending=False).reset_index(drop=True)
        league = store[ckey]
        st.dataframe(league, width="stretch", hide_index=True)
        fig = go.Figure(go.Bar(
            x=league["Strategy"], y=league["Return %"],
            marker_color=np.where(league["Return %"] >= 0, UP, DOWN)))
        fig.update_layout(title="Total return by strategy (%)", height=340,
                          template="plotly_dark",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("⚠️ League tables invite overfitting — a strategy that wins "
                   "on one universe/window can lose on the next. Check "
                   "robustness across periods before trusting a ranking.")
    else:
        st.info("Press **Run all strategies** — the first pass computes "
                "signals for every system, so give it a moment.")

# ─── 📖 Rules ────────────────────────────────────────────────────────────────
with tab_rules:
    st.subheader(strat.name)
    st.markdown(strat.rules_md)
    with st.expander("Shared execution model (applies to every strategy)"):
        st.markdown("""
* Signals evaluate on the **close of bar *i*** → entry at the **open of bar *i + 1*** (no look-ahead).
* The hard stop is **intrabar and conservative**: a gap through the stop fills at the open, otherwise at the stop; on any bar the **stop resolves before targets**.
* Profit targets fill intrabar at the target price; rule exits (Kijun trail, channel break, MA cross-back…) evaluate on the close and exit at the **next open**.
* Trailing stops ratchet on each completed close and apply from the next bar.
* One position per underlier · max positions capped · $0.005/share commission ($1 min) each way · positions still open at the end of data are liquidated at the final close (`OPEN_END`).
* **These are research backtests, not investment advice** — costs, slippage, borrow and survivorship effects in the live market will differ.
""")
