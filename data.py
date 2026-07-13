"""
data.py — universe construction and batched daily downloads (pure yfinance,
no Streamlit imports so the CLI can reuse it).
"""

from __future__ import annotations

import time

import pandas as pd

try:
    import yfinance as yf
except ImportError:                     # allows engine tests without yfinance
    yf = None

try:
    from yfinance import screen, EquityQuery
    HAS_SCREENER = True
except Exception:
    HAS_SCREENER = False

MIN_BARS = 320
BATCH_SIZE = 40

# ─── Built-in fallback universe (NYSE + NASDAQ + TSX mega caps) ──────────────
FALLBACK_UNIVERSE = [
    ("NVDA", "NASDAQ", 3400), ("MSFT", "NASDAQ", 3300), ("AAPL", "NASDAQ", 3200),
    ("GOOGL", "NASDAQ", 2300), ("AMZN", "NASDAQ", 2200), ("META", "NASDAQ", 1500),
    ("AVGO", "NASDAQ", 1100), ("TSLA", "NASDAQ", 1000), ("BRK-B", "NYSE", 990),
    ("LLY", "NYSE", 800), ("WMT", "NYSE", 780), ("JPM", "NYSE", 700), ("V", "NYSE", 620),
    ("XOM", "NYSE", 520), ("ORCL", "NYSE", 510), ("MA", "NYSE", 500), ("UNH", "NYSE", 480),
    ("COST", "NASDAQ", 420), ("PG", "NYSE", 400), ("HD", "NYSE", 390), ("NFLX", "NASDAQ", 380),
    ("JNJ", "NYSE", 370), ("ABBV", "NYSE", 340), ("BAC", "NYSE", 330), ("CRM", "NYSE", 290),
    ("KO", "NYSE", 290), ("TMUS", "NASDAQ", 280), ("CVX", "NYSE", 270), ("AMD", "NASDAQ", 260),
    ("MRK", "NYSE", 250), ("CSCO", "NASDAQ", 250), ("ADBE", "NASDAQ", 240), ("PEP", "NASDAQ", 230),
    ("ACN", "NYSE", 230), ("LIN", "NASDAQ", 220), ("MCD", "NYSE", 220), ("TMO", "NYSE", 210),
    ("WFC", "NYSE", 210), ("GE", "NYSE", 200), ("ABT", "NYSE", 200), ("IBM", "NYSE", 200),
    ("QCOM", "NASDAQ", 190), ("PM", "NYSE", 190), ("AXP", "NYSE", 190), ("CAT", "NYSE", 180),
    ("INTU", "NASDAQ", 180), ("DIS", "NYSE", 180), ("MS", "NYSE", 180), ("NOW", "NYSE", 180),
    ("ISRG", "NASDAQ", 180), ("VZ", "NYSE", 170), ("GS", "NYSE", 170), ("TXN", "NASDAQ", 170),
    ("BKNG", "NASDAQ", 160), ("AMGN", "NASDAQ", 160), ("RTX", "NYSE", 160), ("T", "NYSE", 160),
    ("PLTR", "NASDAQ", 150), ("SPGI", "NYSE", 150), ("UBER", "NYSE", 150), ("CMCSA", "NASDAQ", 150),
    ("NEE", "NYSE", 150), ("PFE", "NYSE", 150), ("UNP", "NYSE", 140), ("LOW", "NYSE", 140),
    ("BLK", "NYSE", 140), ("HON", "NASDAQ", 140), ("PGR", "NYSE", 140), ("AMAT", "NASDAQ", 140),
    ("ETN", "NYSE", 130), ("TJX", "NYSE", 130), ("BSX", "NYSE", 130), ("SYK", "NYSE", 130),
    ("COP", "NYSE", 130), ("BX", "NYSE", 130), ("PANW", "NASDAQ", 130), ("DHR", "NYSE", 130),
    ("ADP", "NASDAQ", 120), ("FI", "NYSE", 120), ("VRTX", "NASDAQ", 120), ("MU", "NASDAQ", 120),
    ("BMY", "NYSE", 110), ("GILD", "NASDAQ", 110), ("SBUX", "NASDAQ", 110), ("LRCX", "NASDAQ", 110),
    ("MDT", "NYSE", 110), ("ADI", "NASDAQ", 110), ("MMC", "NYSE", 110), ("PLD", "NYSE", 100),
    ("INTC", "NASDAQ", 100), ("KLAC", "NASDAQ", 100), ("ANET", "NYSE", 100), ("UPS", "NYSE", 100),
    ("SO", "NYSE", 100), ("CB", "NYSE", 100), ("ELV", "NYSE", 95), ("DE", "NYSE", 95),
    ("AMT", "NYSE", 95), ("REGN", "NASDAQ", 95), ("ICE", "NYSE", 90), ("SHW", "NYSE", 90),
    ("MO", "NYSE", 90), ("APH", "NYSE", 90), ("CI", "NYSE", 90), ("DUK", "NYSE", 90),
    ("WM", "NYSE", 85), ("SCHW", "NYSE", 85), ("ZTS", "NYSE", 85), ("CME", "NASDAQ", 85),
    ("AON", "NYSE", 80), ("GEV", "NYSE", 80), ("CL", "NYSE", 80), ("SNPS", "NASDAQ", 80),
    ("CDNS", "NASDAQ", 80), ("EQIX", "NASDAQ", 80), ("MCK", "NYSE", 80), ("PH", "NYSE", 80),
    ("CVS", "NYSE", 80), ("ITW", "NYSE", 75), ("TGT", "NYSE", 75), ("MSI", "NYSE", 75),
    ("CRWD", "NASDAQ", 75), ("CEG", "NASDAQ", 75), ("PNC", "NYSE", 75), ("USB", "NYSE", 70),
    ("EOG", "NYSE", 70), ("APD", "NYSE", 70), ("FDX", "NYSE", 70), ("CSX", "NASDAQ", 70),
    ("BDX", "NYSE", 70), ("WELL", "NYSE", 70), ("MMM", "NYSE", 70), ("ORLY", "NASDAQ", 70),
    ("AJG", "NYSE", 65), ("TDG", "NYSE", 65), ("MAR", "NASDAQ", 65), ("GD", "NYSE", 65),
    ("EMR", "NYSE", 65), ("NOC", "NYSE", 65), ("ABNB", "NASDAQ", 65), ("COF", "NYSE", 60),
    ("NSC", "NYSE", 60), ("ECL", "NYSE", 60), ("ROP", "NASDAQ", 60), ("SLB", "NYSE", 60),
    ("HLT", "NYSE", 60), ("ADSK", "NASDAQ", 60), ("MELI", "NASDAQ", 60), ("PYPL", "NASDAQ", 60),
    ("AZO", "NYSE", 60), ("WMB", "NYSE", 60), ("TFC", "NYSE", 55), ("PSA", "NYSE", 55),
    ("CARR", "NYSE", 55), ("SPG", "NYSE", 55), ("OKE", "NYSE", 55), ("SRE", "NYSE", 55),
    ("DLR", "NYSE", 55), ("AEP", "NASDAQ", 55), ("GM", "NYSE", 55), ("KMI", "NYSE", 55),
    ("JCI", "NYSE", 55), ("TRV", "NYSE", 55), ("FTNT", "NASDAQ", 55), ("BK", "NYSE", 55),
    ("URI", "NYSE", 50), ("AFL", "NYSE", 50), ("CPRT", "NASDAQ", 50), ("ALL", "NYSE", 50),
    ("MET", "NYSE", 50), ("PCAR", "NASDAQ", 50), ("NXPI", "NASDAQ", 50), ("O", "NYSE", 50),
    ("AMP", "NYSE", 50), ("DASH", "NASDAQ", 50), ("SQ", "NYSE", 50), ("MRVL", "NASDAQ", 50),
    ("RY.TO", "TSX", 180), ("SHOP.TO", "TSX", 130), ("TD.TO", "TSX", 110),
    ("ENB.TO", "TSX", 90), ("BN.TO", "TSX", 80), ("BMO.TO", "TSX", 75),
    ("CP.TO", "TSX", 75), ("CNR.TO", "TSX", 75), ("BNS.TO", "TSX", 65),
    ("CNQ.TO", "TSX", 60), ("TRI.TO", "TSX", 60), ("CM.TO", "TSX", 50),
    ("SU.TO", "TSX", 50), ("ATD.TO", "TSX", 50), ("CSU.TO", "TSX", 50),
    ("TRP.TO", "TSX", 45), ("MFC.TO", "TSX", 45), ("WCN.TO", "TSX", 45),
    ("NTR.TO", "TSX", 35), ("FNV.TO", "TSX", 30), ("SLF.TO", "TSX", 30),
    ("T.TO", "TSX", 30), ("AEM.TO", "TSX", 30), ("WPM.TO", "TSX", 25),
]

EXCHANGE_CODES = {"NYSE": ["NYQ"], "NASDAQ": ["NMS", "NGM", "NCM"], "TSX": ["TOR"]}


def fetch_universe(exchanges: tuple, min_cap_b: float, max_tickers: int,
                   use_live_screener: bool = True) -> tuple[pd.DataFrame, str]:
    """Yahoo EquityQuery screener with the built-in list as fallback."""
    rows, source = [], "Yahoo live screener"
    if use_live_screener and HAS_SCREENER:
        for ex in exchanges:
            query = EquityQuery("and", [
                EquityQuery("is-in", ["exchange"] + EXCHANGE_CODES[ex]),
                EquityQuery("gt", ["intradaymarketcap", min_cap_b * 1e9]),
            ])
            offset = 0
            while True:
                try:
                    res = screen(query, offset=offset, size=250,
                                 sortField="intradaymarketcap", sortAsc=False)
                    quotes = res.get("quotes", [])
                    if not quotes:
                        break
                    rows.extend({"ticker": q["symbol"], "exchange": ex,
                                 "mktcap_b": q.get("marketCap", 0) / 1e9}
                                for q in quotes if "symbol" in q)
                    if len(quotes) < 250:
                        break
                    offset += 250
                    time.sleep(0.4)
                except Exception:
                    break
    if not rows:
        source = "built-in fallback list"
        rows = [{"ticker": t, "exchange": ex, "mktcap_b": cap}
                for t, ex, cap in FALLBACK_UNIVERSE
                if ex in exchanges and cap >= min_cap_b]
    uni = (pd.DataFrame(rows).drop_duplicates("ticker")
           .sort_values("mktcap_b", ascending=False)
           .head(max_tickers).reset_index(drop=True))
    return uni, source


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.DatetimeIndex(df.index).normalize()
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].dropna(how="any")
    return df


# ── timeframes ────────────────────────────────────────────────────────────────
# UI timeframe -> (yfinance interval, resample rule or None, max Yahoo period)
TIMEFRAMES = {
    "1d": ("1d", None, None),      # daily, any period
    "4h": ("1h", "4h", "729d"),    # Yahoo has no 4h — resample from 1h
    "1h": ("1h", None, "729d"),    # Yahoo caps 1h history at ~730 days
}
_PERIOD_DAYS = {"3mo": 90, "6mo": 180, "1y": 365, "2y": 729,
                "3y": 1095, "5y": 1825, "10y": 3650}


def clip_period(period: str, timeframe: str) -> tuple[str, bool]:
    """Clip a UI period to Yahoo's intraday history cap. -> (period, clipped?)"""
    cap = TIMEFRAMES[timeframe][2]
    if cap is None:
        return period, False
    days = _PERIOD_DAYS.get(period, 365)
    cap_days = int(cap.rstrip("d"))
    if days > cap_days:
        return cap, True
    return f"{days}d", False


def resample_ohlcv(df: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """RTH-anchored resample (bars start 09:30 ET -> 4h bars at 09:30, 13:30)."""
    out = (df.resample(rule, offset="9h30min", label="left", closed="left")
             .agg({"Open": "first", "High": "max", "Low": "min",
                   "Close": "last", "Volume": "sum"})
             .dropna(subset=["Open", "High", "Low", "Close"]))
    return out


def _normalize_intraday(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[keep].dropna(how="any")


def download_history(tickers: tuple, period: str = "3y", timeframe: str = "1d",
                     progress=None) -> dict[str, pd.DataFrame]:
    """Batched yf.download for any supported timeframe.

    1d  -> tz-naive daily bars.
    1h  -> tz-naive ET regular-session hourly bars (Yahoo cap ~730 d).
    4h  -> 1h bars resampled to 09:30 / 13:30 ET session bars.
    """
    if yf is None:
        raise RuntimeError("yfinance is not installed")
    interval, rs_rule, _ = TIMEFRAMES[timeframe]
    period, _ = clip_period(period, timeframe)
    norm = _normalize if interval == "1d" else _normalize_intraday
    price_map: dict[str, pd.DataFrame] = {}
    tk = list(dict.fromkeys(tickers))
    batches = [tk[i:i + BATCH_SIZE] for i in range(0, len(tk), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        try:
            raw = yf.download(batch, period=period, interval=interval,
                              auto_adjust=True, progress=False,
                              group_by="ticker", threads=True)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    lvl = 0 if raw.columns.names[0] == "Ticker" else \
                        (1 if raw.columns.names[-1] == "Ticker" else 0)
                    for t in raw.columns.get_level_values(lvl).unique():
                        try:
                            sub = raw.xs(t, axis=1, level=lvl).dropna(how="all")
                            if len(sub):
                                price_map[t] = norm(sub)
                        except Exception:
                            pass
                elif len(batch) == 1:
                    price_map[batch[0]] = norm(raw)
        except Exception:
            pass
        if progress:
            progress((bi + 1) / len(batches))
        time.sleep(0.15)
    if rs_rule:
        price_map = {t: resample_ohlcv(d, rs_rule) for t, d in price_map.items()}
    return {t: d for t, d in price_map.items() if len(d) >= 90}


def download_daily(tickers: tuple, period: str = "3y",
                   progress=None) -> dict[str, pd.DataFrame]:
    """Back-compat wrapper: daily bars."""
    return download_history(tickers, period, "1d", progress)
