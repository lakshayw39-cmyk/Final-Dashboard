"""
strategies.py — the strategy registry.

Every strategy is a `prepare(df) -> df` that adds boolean gate columns,
`long_signal` / `short_signal`, and `long_stop` / `short_stop` (plus optional
`long_exit` / `short_exit` and `long_trail` / `short_trail`).  The shared
engine in engine.py then runs any of them through the exact same
event-driven portfolio simulation.

Families
  ☁️ Ichimoku      : Shiomega Daily · TK Cross + Chikou · Kumo Breakout
                     (ladder exits) · Under Kumo + Weekly HTF
  📐 Price Action  : Trendline Break & Retest · Donchian 55 Trend ·
                     Golden Pullback · RSI-2 Snapback · 52-Week High Momentum
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine import (
    Strategy, ExitSpec, ichimoku, atr, adx, rsi, vwma,
    gold_cross, death_cross, chikou_break_up, chikou_break_down,
    recent, bars_since,
    CROSS_MAX_AGE, SLOPE_LB, SWING_N, DISP,
)

# Tunables shared by the ports of your original scripts
STOP_ATR_BUFFER = 0.10      # Shiomega: stop = level - 0.1 * ATR14
STOP_PCT_BUFFER = 0.005     # v6 dashboard: 0.5 % beyond the swing / Kijun
CLEAN_MARGIN = 0.005        # v6 dashboard: clean-break margin
ADX_MIN = 20.0
TK_CROSS_LB = 15            # v6 dashboard: recent-cross window
SMA_REGIME = 50


def _base(df: pd.DataFrame) -> pd.DataFrame:
    """Shared indicator frame."""
    d = ichimoku(df)
    d["atr14"] = atr(d)
    d["adx14"] = adx(d)
    d["sma50"] = d["Close"].rolling(50).mean()
    d["sma200"] = d["Close"].rolling(200).mean()
    d["swing_low"] = d["Low"].rolling(SWING_N).min()
    d["swing_high"] = d["High"].rolling(SWING_N).max()
    d["tenkan_up"] = d["tenkan"] > d["tenkan"].shift(SLOPE_LB)
    d["tenkan_dn"] = d["tenkan"] < d["tenkan"].shift(SLOPE_LB)
    d["kijun_up"] = d["kijun"] > d["kijun"].shift(SLOPE_LB)
    d["kijun_dn"] = d["kijun"] < d["kijun"].shift(SLOPE_LB)
    return d


def _fresh(flag: pd.Series) -> pd.Series:
    return flag & ~flag.shift(1, fill_value=False)


# ═════════════════════════════════ 1 · SHIOMEGA DAILY ════════════════════════
def prep_shiomega(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)

    gc = (gold_cross(d) & (d["Close"] < d["cloud_bot"])).fillna(False)
    dc = (death_cross(d) & (d["Close"] > d["cloud_top"])).fillna(False)
    d["gold_cross_ok"], d["death_cross_ok"] = gc, dc
    d["long_cross_recent"] = recent(gc, CROSS_MAX_AGE)
    d["short_cross_recent"] = recent(dc, CROSS_MAX_AGE)
    d["bars_since_gold"] = bars_since(gc)
    d["bars_since_death"] = bars_since(dc)

    bku, bkd = chikou_break_up(d), chikou_break_down(d)
    d["chikou_up"], d["chikou_dn"] = bku, bkd
    d["chikou_up_fresh"] = _fresh(bku)
    d["chikou_dn_fresh"] = _fresh(bkd)

    d["regime_long"] = d["Close"] > d["sma50"]
    d["regime_short"] = d["Close"] < d["sma50"]

    d["long_signal"] = (d["long_cross_recent"] & d["tenkan_up"]
                        & d["chikou_up_fresh"] & d["regime_long"])
    d["short_signal"] = (d["short_cross_recent"] & d["tenkan_dn"]
                         & d["chikou_dn_fresh"] & d["regime_short"])

    d["long_stop"] = np.minimum(d["kijun"], d["swing_low"]) - STOP_ATR_BUFFER * d["atr14"]
    d["short_stop"] = np.maximum(d["kijun"], d["swing_high"]) + STOP_ATR_BUFFER * d["atr14"]

    d["long_exit"] = d["Close"] < d["kijun"]
    d["short_exit"] = d["Close"] > d["kijun"]
    return d


SHIOMEGA = Strategy(
    key="shiomega", name="Shiomega Daily 潮目", family="Ichimoku",
    tagline="TK cross on the wrong side of the Kumo is the heads-up; a fresh, "
            "clean Chikou breakout is the trigger. Ride the Kijun.",
    sides=("LONG", "SHORT"),
    prepare=prep_shiomega,
    gates={
        "LONG": [("Gold cross < Kumo (≤40 b)", "long_cross_recent"),
                 ("Tenkan rising (3 b)", "tenkan_up"),
                 ("Fresh Chikou breakout", "chikou_up_fresh"),
                 ("Close > SMA50", "regime_long")],
        "SHORT": [("Death cross > Kumo (≤40 b)", "short_cross_recent"),
                  ("Tenkan falling (3 b)", "tenkan_dn"),
                  ("Fresh Chikou breakdown", "chikou_dn_fresh"),
                  ("Close < SMA50", "regime_short")],
    },
    exit=ExitSpec(rule_exit=True, rule_label="KIJUN_TRAIL"),
    rules_md="""
**Idea (潮目が変わる — "the tide is turning").** An early Tenkan/Kijun cross on the
*wrong* side of the cloud flags a possible regime change; the trade only triggers
when the Chikou span later confirms with a fresh, clean breakout.

**Long gates** — all must be true on the daily close:
L1 · Tenkan gold-crossed Kijun while price was **below** the Kumo, within the last 40 bars.
L2 · Tenkan sloping up over the last 3 bars.
L3 · **Fresh** clean Chikou breakout — close clears the 11-bar high window around the
Chikou position (bars −31…−21), and hadn't cleared it yesterday.
L4 · Regime: close above SMA(50). *(Shorts fully mirrored.)*

**Risk.** Hard stop = min(Kijun, 10-bar swing low) − 0.1 × ATR(14), static.
Kijun trail: a close through the Kijun against the position exits at the next open.

*Source: direct port of your `shiomega_engine.py`.*
""")


# ═════════════════════════ 2 · TK CROSS + CHIKOU (classic) ═══════════════════
def prep_tk_cross(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)

    gc = (gold_cross(d) & (d["tenkan"] < d["cloud_bot"])).fillna(False)
    dc = (death_cross(d) & (d["tenkan"] > d["cloud_top"])).fillna(False)
    d["long_cross_recent"] = recent(gc, TK_CROSS_LB)
    d["short_cross_recent"] = recent(dc, TK_CROSS_LB)
    d["tk_bull"] = d["tenkan"] > d["kijun"]
    d["tk_bear"] = d["tenkan"] < d["kijun"]

    ref_hi = d["High"].shift(DISP)
    ref_lo = d["Low"].shift(DISP)
    d["chikou_bo"] = (d["Close"] > ref_hi).fillna(False)
    d["chikou_bd"] = (d["Close"] < ref_lo).fillna(False)
    rng = d["High"] - d["Low"]
    mid = (d["High"] + d["Low"]) / 2
    d["clean_up"] = ((d["Close"] > ref_hi * (1 + CLEAN_MARGIN))
                     & (d["Close"] > d["Open"]) & (rng > 0)
                     & (d["Close"] >= mid)).fillna(False)
    d["clean_dn"] = ((d["Close"] < ref_lo * (1 - CLEAN_MARGIN))
                     & (d["Close"] < d["Open"]) & (rng > 0)
                     & (d["Close"] <= mid)).fillna(False)

    d["regime_long"] = d["Close"] > d["sma50"]
    d["regime_short"] = d["Close"] < d["sma50"]
    d["adx_ok"] = d["adx14"] >= ADX_MIN

    d["long_signal"] = (d["long_cross_recent"] & d["tk_bull"] & d["tenkan_up"]
                        & d["chikou_bo"] & d["clean_up"]
                        & d["regime_long"] & d["adx_ok"])
    d["short_signal"] = (d["short_cross_recent"] & d["tk_bear"] & d["tenkan_dn"]
                         & d["chikou_bd"] & d["clean_dn"]
                         & d["regime_short"] & d["adx_ok"])

    d["long_stop"] = np.minimum(d["kijun"], d["swing_low"]) * (1 - STOP_PCT_BUFFER)
    d["short_stop"] = np.maximum(d["kijun"], d["swing_high"]) * (1 + STOP_PCT_BUFFER)

    d["long_exit"] = d["Close"] < d["kijun"] * (1 - STOP_PCT_BUFFER)
    d["short_exit"] = d["Close"] > d["kijun"] * (1 + STOP_PCT_BUFFER)
    return d


TK_CROSS = Strategy(
    key="tk_cross", name="TK Cross + Chikou", family="Ichimoku",
    tagline="Early-reversal TK cross beyond the Kumo, entered on a clean Chikou "
            "candle. 50 % booked at 1R, the runner rides the Kijun.",
    sides=("LONG", "SHORT"),
    prepare=prep_tk_cross,
    gates={
        "LONG": [("Gold cross < Kumo (≤15 b)", "long_cross_recent"),
                 ("TK > KJ now", "tk_bull"),
                 ("Tenkan rising (3 b)", "tenkan_up"),
                 ("Chikou breakout", "chikou_bo"),
                 ("Clean break candle", "clean_up"),
                 ("Close > SMA50", "regime_long"),
                 ("ADX ≥ 20", "adx_ok")],
        "SHORT": [("Death cross > Kumo (≤15 b)", "short_cross_recent"),
                  ("TK < KJ now", "tk_bear"),
                  ("Tenkan falling (3 b)", "tenkan_dn"),
                  ("Chikou breakdown", "chikou_bd"),
                  ("Clean break candle", "clean_dn"),
                  ("Close < SMA50", "regime_short"),
                  ("ADX ≥ 20", "adx_ok")],
    },
    exit=ExitSpec(targets=(("r", 1.0, 0.5),),
                  rule_exit=True, rule_label="KIJUN_TRAIL"),
    rules_md="""
**Idea.** The classic early-reversal play: a Tenkan/Kijun cross on the *far* side of
the cloud is the heads-up; the entry is a **clean** Chikou-breakout candle (green,
closing in its upper half, clearing the level by ≥ 0.5 %), with trend strength and
regime filters.

**Long gates (7).** Recent gold cross below the Kumo (≤ 15 bars) · TK > KJ now ·
Tenkan rising · Chikou breakout (close > high 26 bars back) · clean break candle ·
close > SMA(50) · ADX(14) ≥ 20. *(Shorts mirrored.)*

**Risk & exits.** Stop beyond the **wider** of Kijun or the 10-bar swing, ± 0.5 %.
50 % of the position is booked at **1R**; the runner rides the Kijun trail (close
through Kijun ± 0.5 % exits at the next open).

*Source: port of "TK Cross" from your `ichimoku_dashboard` v6 (video method + SMA50).*
""")


# ═══════════════ 3 · ICHIMOKU BASIC BACKTEST — LADDER EXITS ══════════════════
def prep_ichimoku_basic(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    cross_up = ((d["Close"] > d["cloud_top"])
                & (d["Close"].shift(1) <= d["cloud_top"].shift(1))).fillna(False)
    d["kumo_cross"] = cross_up
    d["tk_bull"] = d["tenkan"] > d["kijun"]

    d["long_signal"] = (cross_up & d["tk_bull"]
                        & d["tenkan_up"] & d["kijun_up"])
    d["short_signal"] = False
    d["long_stop"] = np.nan          # overridden by stop_pct at fill
    d["short_stop"] = np.nan
    return d


ICHIMOKU_BASIC = Strategy(
    key="ichimoku_basic", name="Ichimoku Basic Backtest", family="Ichimoku",
    tagline="Your original cloud-breakout rules: close through the Kumo with "
            "TK aligned and both lines rising; −10 % stop, +10/+20/+25 % ladder.",
    sides=("LONG",),
    prepare=prep_ichimoku_basic,
    gates={
        "LONG": [("Fresh close across Kumo top", "kumo_cross"),
                 ("TK > KJ", "tk_bull"),
                 ("Tenkan rising (3 b)", "tenkan_up"),
                 ("Kijun rising (3 b)", "kijun_up")],
    },
    exit=ExitSpec(stop_pct=0.10,
                  targets=(("pct", 0.10, 0.5), ("pct", 0.20, 0.5),
                           ("pct", 0.25, 1.0))),
    rules_md="""
**Idea.** The simplest Ichimoku trade there is — the first close through the
top of the cloud with the Tenkan/Kijun already in gear — sized so that the ladder
of profit-takes pays for the occasional 10 % stop-out.

**Long gates (4).** Fresh close across the Kumo top (previous bar ≤ cloud, this
bar above — the "breakout event", so the system doesn't re-fire on every bar
above the cloud) · Tenkan > Kijun · Tenkan rising (3 b) · Kijun rising (3 b).

**Risk & exits (from the entry fill).** Stop −10 %. Targets: **+10 %** sell 50 %,
**+20 %** sell 50 % of the remainder, **+25 %** close the rest. No other exit —
the ladder or the stop decides.

*Source: faithful port of your `Ichimoku_basic_backtest` script. Long-only.*
""")


# ═══════════════════ 4 · UNDER KUMO + WEEKLY HTF CONFIRM ═════════════════════
def prep_under_kumo(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)

    gc, dc = gold_cross(d), death_cross(d)
    d["long_cross_recent"] = recent(gc, TK_CROSS_LB)
    d["short_cross_recent"] = recent(dc, TK_CROSS_LB)
    d["tk_bull"] = d["tenkan"] > d["kijun"]
    d["tk_bear"] = d["tenkan"] < d["kijun"]
    d["under_kumo"] = d["Close"] < d["cloud_bot"]
    d["above_kumo"] = d["Close"] > d["cloud_top"]

    ref_hi, ref_lo = d["High"].shift(DISP), d["Low"].shift(DISP)
    d["chikou_bo_m"] = (d["Close"] > ref_hi * (1 + CLEAN_MARGIN)).fillna(False)
    d["chikou_bd_m"] = (d["Close"] < ref_lo * (1 - CLEAN_MARGIN)).fillna(False)

    # Weekly HTF cloud position, lagged one completed weekly bar (no lookahead)
    try:
        w = d.resample("W-FRI", label="left", closed="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        ).dropna(how="any")
        wi = ichimoku(w)
        bull = (w["Close"] > wi["cloud_top"]).shift(1)
        bear = (w["Close"] < wi["cloud_bot"]).shift(1)
        d["htf_bull"] = bull.reindex(d.index, method="ffill").fillna(False).astype(bool)
        d["htf_bear"] = bear.reindex(d.index, method="ffill").fillna(False).astype(bool)
    except Exception:
        d["htf_bull"] = False
        d["htf_bear"] = False

    d["long_signal"] = (d["long_cross_recent"] & d["tk_bull"] & d["under_kumo"]
                        & d["chikou_bo_m"] & d["htf_bull"])
    d["short_signal"] = (d["short_cross_recent"] & d["tk_bear"] & d["above_kumo"]
                         & d["chikou_bd_m"] & d["htf_bear"])

    d["long_stop"] = d["swing_low"] * (1 - STOP_PCT_BUFFER)
    d["short_stop"] = d["swing_high"] * (1 + STOP_PCT_BUFFER)
    d["long_exit"] = d["Close"] < d["kijun"] * (1 - STOP_PCT_BUFFER)
    d["short_exit"] = d["Close"] > d["kijun"] * (1 + STOP_PCT_BUFFER)
    return d


UNDER_KUMO = Strategy(
    key="under_kumo", name="Under Kumo + Weekly HTF", family="Ichimoku",
    tagline="Buy the reversal while price is still under the daily cloud — but "
            "only when the weekly chart is already above its own cloud.",
    sides=("LONG", "SHORT"),
    prepare=prep_under_kumo,
    gates={
        "LONG": [("Gold cross (≤15 b)", "long_cross_recent"),
                 ("TK > KJ now", "tk_bull"),
                 ("Price under Kumo", "under_kumo"),
                 ("Chikou breakout +0.5 %", "chikou_bo_m"),
                 ("Weekly above its Kumo", "htf_bull")],
        "SHORT": [("Death cross (≤15 b)", "short_cross_recent"),
                  ("TK < KJ now", "tk_bear"),
                  ("Price above Kumo", "above_kumo"),
                  ("Chikou breakdown −0.5 %", "chikou_bd_m"),
                  ("Weekly below its Kumo", "htf_bear")],
    },
    exit=ExitSpec(targets=(("r", 1.0, 0.5),),
                  rule_exit=True, rule_label="KIJUN_TRAIL"),
    rules_md="""
**Idea.** Counter-position entries under the daily cloud are only worth taking when
a higher timeframe says the *real* trend is already up — the weekly cloud does the
arbitration.

**Long gates (5).** Recent TK gold cross, any location (≤ 15 bars) · TK > KJ now ·
close still **below** the daily Kumo · Chikou breakout clearing by ≥ 0.5 % ·
last completed **weekly** close above the weekly Kumo (lagged one weekly bar — no
lookahead). *(Shorts mirrored with the weekly below its cloud.)*

**Risk & exits.** Stop 0.5 % beyond the 10-bar swing. 50 % booked at 1R; the runner
rides the daily Kijun trail.

*Source: port of "Under Kumo + HTF" from your v6 dashboard, with the HTF fixed to
weekly for this daily app.*
""")


# ═══════════════ 5 · TRENDLINE BREAK & RETEST (price action) ═════════════════
_PIVOT_W = 4
_MIN_TREND, _MAX_TREND = 10, 150
_BO_CONFIRM = 1
_RETEST_WIN = 30
_RETEST_TOL = 0.025
_MIN_SLOPE = -0.0002
_MIN_TOUCH = 3
_SL_BUFFER = 0.005
_SEG_LEN = 320            # bars examined per episode window


def _fit_tl(closes: np.ndarray, highs: np.ndarray, lo_i: int, hi_i: int):
    """Best descending trendline (scored by wick touches, then span) inside
    closes[lo_i:hi_i]. Returns (slope, intercept, p1, p2, touches) in GLOBAL
    bar indices, or None."""
    seg = closes[lo_i:hi_i]
    n = len(seg)
    piv = [i for i in range(_PIVOT_W, n - _PIVOT_W)
           if seg[i] == seg[i - _PIVOT_W:i + _PIVOT_W + 1].max()]
    best, best_score = None, (-1, 0)
    for a in range(len(piv)):
        for b in range(a + 1, len(piv)):
            p1, p2 = piv[a], piv[b]
            span = p2 - p1
            if not (_MIN_TREND <= span <= _MAX_TREND):
                continue
            slope = (seg[p2] - seg[p1]) / span
            if slope >= _MIN_SLOPE:
                continue
            icpt = seg[p1] - slope * p1
            ks = np.arange(p1, p2 + 1)
            line = slope * ks + icpt
            if not np.all(seg[p1:p2 + 1] <= line * 1.003):
                continue
            hseg = highs[lo_i + p1:lo_i + p2 + 1]
            cseg = seg[p1:p2 + 1]
            touches = int(np.sum((hseg >= line * (1 - _RETEST_TOL))
                                 & (cseg < line * 1.002)))
            if touches < _MIN_TOUCH:
                continue
            score = (touches, span)
            if score > best_score:
                best_score = score
                # convert to global x so slope*global_i + icpt_g works
                icpt_g = seg[p1] - slope * (lo_i + p1)
                best = (slope, icpt_g, lo_i + p1, lo_i + p2, touches)
    return best


def prep_trendline_retest(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    closes = d["Close"].to_numpy(dtype=float)
    highs = d["High"].to_numpy(dtype=float)
    lows = d["Low"].to_numpy(dtype=float)
    n = len(d)

    sig = np.zeros(n, dtype=bool)
    stops = np.full(n, np.nan)
    tl_ok = np.zeros(n, dtype=bool)
    bo_ok = np.zeros(n, dtype=bool)

    start = 0
    while start < n - _MIN_TREND:
        hi_i = min(n, start + _SEG_LEN)
        tl = _fit_tl(closes, highs, start, hi_i)
        if tl is None:
            start += _SEG_LEN // 2
            continue
        slope, icpt, p1, p2, _ = tl
        # most recent wick touch on the line -> retest reference level
        ks = np.arange(p1, p2 + 1)
        line = slope * ks + icpt
        touch = (highs[p1:p2 + 1] >= line * (1 - _RETEST_TOL)) \
            & (closes[p1:p2 + 1] < line * 1.002)
        t_idx = np.where(touch)[0]
        if len(t_idx) < _MIN_TOUCH:
            start = p2 + 1
            continue
        wick_level = highs[p1 + t_idx[-1]]
        tl_ok[p2:min(n, p2 + _RETEST_WIN + _BO_CONFIRM + 20)] = True

        # confirmed breakout close above the line
        bo = -1
        for i in range(p2 + 1, n - _BO_CONFIRM - 1):
            if closes[i] > slope * i + icpt and all(
                    closes[i + k] > slope * (i + k) + icpt
                    for k in range(1, _BO_CONFIRM + 1)):
                bo = i
                break
        if bo < 0:
            start = p2 + 1
            continue
        bo_ok[bo:min(n, bo + _RETEST_WIN + 1)] = True

        # retest of the wick level (or the extended line) that holds
        found = -1
        for i in range(bo + 1, min(bo + _RETEST_WIN + 1, n - 2)):
            c = closes[i]
            tlv = slope * i + icpt
            near = (abs(c - wick_level) / wick_level < _RETEST_TOL
                    or abs(c - tlv) / max(tlv, 1e-9) < _RETEST_TOL * 1.5)
            if near and c >= wick_level * (1 - _RETEST_TOL):
                sl = lows[i] * (1 - _SL_BUFFER)
                if c - sl > 0:
                    sig[i] = True
                    stops[i] = sl
                    found = i
                    break
        start = (found if found > 0 else bo) + 1

    d["tl_active"] = tl_ok
    d["bo_recent"] = bo_ok
    d["retest_now"] = sig
    d["long_signal"] = sig
    d["short_signal"] = False
    d["long_stop"] = stops
    d["short_stop"] = np.nan
    return d


TRENDLINE_RETEST = Strategy(
    key="tl_retest", name="Trendline Break & Retest", family="Price Action",
    tagline="Descending trendline with ≥3 wick touches → confirmed breakout → "
            "buy the retest. 50 % at 1.5R (stop to BE), the rest at 3R.",
    sides=("LONG",),
    prepare=prep_trendline_retest,
    gates={
        "LONG": [("Descending TL (≥3 wick touches)", "tl_active"),
                 ("Confirmed breakout ≤30 b", "bo_recent"),
                 ("Retest holding wick level", "retest_now")],
    },
    exit=ExitSpec(targets=(("r", 1.5, 0.5), ("r", 3.0, 1.0)),
                  breakeven_after=0),
    rules_md="""
**Idea.** Your descending-trendline v5 system: a downtrend line respected by at
least **3 wick touches** breaks to the upside, then price comes back to kiss the
most recent wick-touch level — that hold is the entry.

**Setup pipeline (all on daily closes).**
1 · Pivot highs (4-bar window) fit the best descending trendline — scored by wick
touches, then span (10–150 bars).
2 · Breakout = close above the line, confirmed by the next close.
3 · Retest within 30 bars: close back within 2.5 % of the wick level (or 3.75 % of
the extended line) while holding above it → signal; entry at the next open.

**Risk & exits.** Stop = retest low − 0.5 %. **1.5R** books 50 % and ratchets the
stop to breakeven; **3R** closes the rest. Intrabar fills, stop-first.

*Source: port of `Price_action_w_retest` v5 (two-legged 1.5R / 3R exit model),
run episodically through history instead of once per ticker.*
""")


# ═══════════════════════ 6 · DONCHIAN 55 TREND (Turtle) ══════════════════════
def prep_donchian(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    d["don55_hi"] = d["High"].rolling(55).max().shift(1)
    d["don55_lo"] = d["Low"].rolling(55).min().shift(1)
    d["don20_hi"] = d["High"].rolling(20).max().shift(1)
    d["don20_lo"] = d["Low"].rolling(20).min().shift(1)

    d["bo_up"] = _fresh((d["Close"] > d["don55_hi"]).fillna(False))
    d["bo_dn"] = _fresh((d["Close"] < d["don55_lo"]).fillna(False))
    d["regime_long"] = d["Close"] > d["sma200"]
    d["regime_short"] = d["Close"] < d["sma200"]

    d["long_signal"] = d["bo_up"] & d["regime_long"]
    d["short_signal"] = d["bo_dn"] & d["regime_short"]
    d["long_stop"] = d["Close"] - 2.0 * d["atr14"]
    d["short_stop"] = d["Close"] + 2.0 * d["atr14"]
    d["long_exit"] = d["Close"] < d["don20_lo"]
    d["short_exit"] = d["Close"] > d["don20_hi"]
    return d


DONCHIAN = Strategy(
    key="donchian55", name="Donchian 55 Trend", family="Price Action",
    tagline="Turtle-style: fresh 55-bar breakout with the 200-day tailwind, "
            "2-ATR stop, exit on a 20-bar channel break.",
    sides=("LONG", "SHORT"),
    prepare=prep_donchian,
    gates={
        "LONG": [("Fresh close > 55-bar high", "bo_up"),
                 ("Close > SMA200", "regime_long")],
        "SHORT": [("Fresh close < 55-bar low", "bo_dn"),
                  ("Close < SMA200", "regime_short")],
    },
    exit=ExitSpec(rule_exit=True, rule_label="CHANNEL_EXIT"),
    rules_md="""
**Idea.** The classic Turtle trend-following core: buy fresh strength, hold until
the market takes the trend away. Low win rate, big right tail — the profit factor
lives in the outliers.

**Long gates (2).** Fresh close above the prior 55-bar high (yesterday wasn't) ·
close above SMA(200). *(Shorts mirrored below the 55-bar low / SMA200.)*

**Risk & exits.** Initial stop = signal close − 2 × ATR(14), intrabar. Exit rule:
a close below the prior 20-bar low leaves at the next open.

*New addition — the standard long-horizon breakout benchmark to test your
Ichimoku systems against.*
""")


# ═══════════════════════════ 7 · GOLDEN PULLBACK ═════════════════════════════
def prep_golden_pullback(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    d["ema21"] = d["Close"].ewm(span=21, adjust=False).mean()
    d["golden"] = d["sma50"] > d["sma200"]
    d["regime_long"] = d["Close"] > d["sma200"]
    touched = (d["Low"] <= d["ema21"]).fillna(False)
    d["touched21"] = recent(touched, 3)
    d["reclaim"] = (d["Close"] > d["ema21"]).fillna(False)
    d["resume"] = (d["Close"] > d["High"].shift(1)).fillna(False)

    raw = (d["golden"] & d["regime_long"] & d["touched21"]
           & d["reclaim"] & d["resume"])
    d["long_signal"] = _fresh(raw)
    d["short_signal"] = False
    d["long_stop"] = d["swing_low"] - STOP_ATR_BUFFER * d["atr14"]
    d["short_stop"] = np.nan
    d["long_exit"] = d["Close"] < d["sma50"]
    d["short_exit"] = False
    return d


GOLDEN_PULLBACK = Strategy(
    key="golden_pullback", name="Golden Pullback", family="Price Action",
    tagline="In a golden-cross regime, buy the first thrust off the 21-EMA. "
            "Half at 1R, runner holds until SMA50 breaks.",
    sides=("LONG",),
    prepare=prep_golden_pullback,
    gates={
        "LONG": [("SMA50 > SMA200 (golden)", "golden"),
                 ("Close > SMA200", "regime_long"),
                 ("Touched EMA21 ≤3 b", "touched21"),
                 ("Close back above EMA21", "reclaim"),
                 ("Close > prior high", "resume")],
    },
    exit=ExitSpec(targets=(("r", 1.0, 0.5),),
                  rule_exit=True, rule_label="SMA50_BREAK"),
    rules_md="""
**Idea.** Trend-continuation, not prediction: the market is already in a golden-cross
uptrend, dips into the 21-EMA, and you buy the first bar that proves demand — a close
back above the EMA that also takes out the prior bar's high.

**Long gates (5).** SMA50 > SMA200 · close > SMA200 · low touched the 21-EMA within
the last 3 bars · close back above the 21-EMA · close above the prior bar's high.
Only the *first* qualifying bar signals.

**Risk & exits.** Stop = 10-bar swing low − 0.1 × ATR(14). 50 % booked at **1R**; the
runner stays on until a close below SMA(50) (exit next open).

*New addition — the pullback complement to your breakout systems.*
""")


# ═══════════════════════════ 8 · RSI-2 SNAPBACK ══════════════════════════════
def prep_rsi2(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    d["rsi2"] = rsi(d["Close"], 2)
    d["sma5"] = d["Close"].rolling(5).mean()
    d["regime_long"] = d["Close"] > d["sma200"]
    d["oversold"] = d["rsi2"] < 10
    d["below_mean"] = d["Close"] < d["sma5"]

    d["long_signal"] = d["regime_long"] & d["oversold"] & d["below_mean"]
    d["short_signal"] = False
    d["long_stop"] = d["Close"] - 3.0 * d["atr14"]
    d["short_stop"] = np.nan
    d["long_exit"] = d["Close"] > d["sma5"]
    d["short_exit"] = False
    return d


RSI2 = Strategy(
    key="rsi2", name="RSI-2 Snapback", family="Price Action",
    tagline="Connors-style mean reversion: buy panic dips inside a 200-day "
            "uptrend, sell the snap back above the 5-day mean.",
    sides=("LONG",),
    prepare=prep_rsi2,
    gates={
        "LONG": [("Close > SMA200", "regime_long"),
                 ("RSI(2) < 10", "oversold"),
                 ("Close < SMA5", "below_mean")],
    },
    exit=ExitSpec(rule_exit=True, rule_label="MEAN_REVERT", max_bars=15),
    rules_md="""
**Idea.** Larry Connors' short-term mean reversion: extreme 2-period RSI readings in
stocks that are *above* their 200-day average resolve up far more often than not.
High win rate, small average win — the opposite temperament to Donchian 55.

**Long gates (3).** Close > SMA(200) · RSI(2) < 10 · close < SMA(5).

**Risk & exits.** Disaster stop = signal close − 3 × ATR(14) (rarely touched).
Exit rule: first close back **above** the 5-day SMA leaves at the next open;
a 15-bar time stop cleans up anything that stalls.

*New addition — a high-win-rate diversifier that tends to fire exactly when the
trend systems are flat.*
""")


# ═══════════════════════ 9 · 52-WEEK HIGH MOMENTUM ═══════════════════════════
def prep_high52(df: pd.DataFrame) -> pd.DataFrame:
    d = _base(df)
    roll_max = d["Close"].rolling(252).max()
    d["new_high"] = _fresh((d["Close"] >= roll_max).fillna(False))
    d["regime_long"] = d["Close"] > d["sma50"]
    d["vol_ok"] = (d["Volume"] > 1.2 * d["Volume"].rolling(20).mean()).fillna(False)

    d["long_signal"] = d["new_high"] & d["regime_long"] & d["vol_ok"]
    d["short_signal"] = False
    d["long_stop"] = d["Close"] - 2.5 * d["atr14"]
    d["short_stop"] = np.nan
    # Chandelier trail (22-bar high − 3 ATR), ratchets up only
    d["long_trail"] = d["High"].rolling(22).max() - 3.0 * d["atr14"]
    d["long_exit"] = d["Close"] < d["sma50"]
    d["short_exit"] = False
    return d


HIGH52 = Strategy(
    key="high52", name="52-Week High Momentum", family="Price Action",
    tagline="Buy fresh 52-week closing highs on expanding volume; a chandelier "
            "trail and the SMA50 protect the gains.",
    sides=("LONG",),
    prepare=prep_high52,
    gates={
        "LONG": [("Fresh 252-bar closing high", "new_high"),
                 ("Close > SMA50", "regime_long"),
                 ("Volume ≥ 1.2× 20-bar avg", "vol_ok")],
    },
    exit=ExitSpec(rule_exit=True, rule_label="SMA50_BREAK", trail_cols=True),
    rules_md="""
**Idea.** The 52-week-high effect: stocks printing fresh yearly highs on real volume
keep outperforming because holders have no overhead supply to sell into. One of the
most persistent momentum anomalies in the literature.

**Long gates (3).** Fresh 252-bar closing high (yesterday wasn't) · close > SMA(50) ·
volume ≥ 1.2 × its 20-bar average.

**Risk & exits.** Initial stop = signal close − 2.5 × ATR(14). A **chandelier trail**
(22-bar high − 3 × ATR) ratchets the stop up on every close; a close below SMA(50)
also exits at the next open — whichever comes first.

*New addition — the pure-momentum bookend to the mean-reversion sleeve.*
""")


# ═══════════════════════════════ REGISTRY ════════════════════════════════════
STRATEGIES: dict[str, Strategy] = {
    s.key: s for s in [
        SHIOMEGA, TK_CROSS, ICHIMOKU_BASIC, UNDER_KUMO,
        TRENDLINE_RETEST, DONCHIAN, GOLDEN_PULLBACK, RSI2, HIGH52,
    ]
}

FAMILY_ICON = {"Ichimoku": "☁️", "Price Action": "📐"}


def strategy_label(key: str) -> str:
    s = STRATEGIES[key]
    return f"{FAMILY_ICON[s.family]}  {s.name}"
