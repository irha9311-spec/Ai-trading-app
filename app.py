import re
import time
from io import StringIO
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

st.set_page_config(page_title="Chart AI Scan — Live", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #0b2421 0%, #050809 55%, #030506 100%);
        color: #e6f4f1;
    }
    .stPlotlyChart, .js-plotly-plot, .plot-container, .svg-container {
        touch-action: pan-x pan-y pinch-zoom !important;
        overscroll-behavior: contain !important;
    }
    .scan-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(12, 31, 29, 0.85);
        border: 1px solid rgba(45, 212, 191, 0.25);
        border-radius: 18px;
        padding: 14px 18px;
        margin-bottom: 14px;
    }
    .scan-title {
        font-size: 20px;
        font-weight: 800;
        color: #ecfdf5;
        letter-spacing: 0.3px;
    }
    .live-pill {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.55);
        color: #6ee7b7;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }
    .scan-card {
        background: rgba(10, 22, 22, 0.9);
        border: 1px solid rgba(45, 212, 191, 0.18);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .card-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
    }
    .card-label {
        font-size: 14px;
        font-weight: 700;
        color: #f0fdfa;
    }
    .card-sub {
        font-size: 12px;
        color: #94a3b8;
    }
    .card-val-green {
        font-size: 16px;
        font-weight: 800;
        color: #34d399;
        font-family: monospace;
    }
    .card-val-red {
        font-size: 16px;
        font-weight: 800;
        color: #f87171;
        font-family: monospace;
    }
    .card-val-cyan {
        font-size: 16px;
        font-weight: 800;
        color: #2dd4bf;
        font-family: monospace;
    }
    .sl-card {
        background: rgba(69, 10, 10, 0.55);
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-radius: 16px;
        padding: 14px 16px;
        margin-top: 8px;
    }
    .hero-dir-up {
        font-size: 38px;
        font-weight: 900;
        color: #22c55e;
        line-height: 1.05;
    }
    .hero-dir-down {
        font-size: 38px;
        font-weight: 900;
        color: #ef4444;
        line-height: 1.05;
    }
    .hero-dir-wait {
        font-size: 38px;
        font-weight: 900;
        color: #facc15;
        line-height: 1.05;
    }
    .hero-conf {
        font-size: 34px;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.05;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
    confidence_pct: int = 75
    resistance_level: str = "N/A"
    support_level: str = "N/A"
    entry_price: str
    stop_loss: str
    tp1: str
    tp2: str
    tp3: str
    take_profit: str
    risk_reward: str
    market_structure: str
    liquidity_zone: str
    fvg_zone: str
    order_block: str
    reason: str


MODELS = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]

MARKET_ASSETS = {
    "XAUUSD+ (MT5 Gold)": ("mt5_gold", "XAU/USD"),
    "XAUUSDT (Gold Futures)": ("futures", "XAUUSDT"),
    "PAXG/USDT (Gold Token)": ("crypto", "PAXGUSDT"),
    "XAU/USD (Gold Spot)": ("metal_fx", "XAUUSD"),
    "BTC/USDT (Bitcoin)": ("crypto", "BTCUSDT"),
    "ETH/USDT (Ethereum)": ("crypto", "ETHUSDT"),
    "SOL/USDT (Solana)": ("crypto", "SOLUSDT"),
    "EUR/USD (Euro / USD)": ("metal_fx", "EURUSD"),
    "GBP/USD (British Pound / USD)": ("metal_fx", "GBPUSD"),
    "USD/JPY (USD / Yen)": ("metal_fx", "USDJPY"),
}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]


def plotly_chart_compat(fig, config=None):
    try:
        st.plotly_chart(fig, width="stretch", config=config)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=config)


def image_compat(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def parse_price(value: str) -> float | None:
    if not value:
        return None
    match = re.search(r"[-+]?\d*\.?\d+", value.replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def price_decimals(price: float) -> int:
    abs_p = abs(price)
    if abs_p >= 500:
        return 2
    if abs_p >= 10:
        return 3
    if abs_p >= 1:
        return 4
    return 5


def format_price(price: float | None) -> str:
    if price is None:
        return "N/A"
    return f"{price:.{price_decimals(price)}f}"


def get_pip_size(kind: str, code: str, price: float) -> float:
    code_up = f"{kind} {code}".upper()
    if "MT5_GOLD" in code_up or "FUTURES" in code_up or "XAU" in code_up or "PAXG" in code_up:
        return 0.1
    if "JPY" in code_up:
        return 0.01
    if "METAL_FX" in code_up or "FX_RATE" in code_up:
        return 0.0001
    if price >= 100:
        return 1.0
    if price >= 1:
        return 0.01
    return 0.0001


def price_to_pips(entry: float | None, target: float | None, pip_size: float) -> float:
    if entry is None or target is None or pip_size <= 0:
        return 0.0
    return abs(target - entry) / pip_size


def compute_three_tps(
    signal_obj: TradeSignal, last_close: float
) -> tuple[float | None, float | None, float | None]:
    entry = parse_price(signal_obj.entry_price) or last_close
    sl = parse_price(signal_obj.stop_loss)
    tp3 = parse_price(signal_obj.tp3) or parse_price(signal_obj.take_profit)

    if tp3 is None and sl is not None and entry != sl:
        risk_dist = abs(entry - sl)
        direction = (
            1.0
            if signal_obj.decision == "BUY"
            else -1.0
            if signal_obj.decision == "SELL"
            else (1.0 if entry > sl else -1.0)
        )
        tp3 = entry + direction * risk_dist * 3.0

    if tp3 is None:
        return None, None, None

    total_move = tp3 - entry
    tp1 = entry + total_move * (1.0 / 3.0)
    tp2 = entry + total_move * (2.0 / 3.0)
    return tp1, tp2, tp3


def align_signal_to_live_price(
    signal: TradeSignal, last_close: float, max_drift_pct: float = 1.0
) -> tuple[TradeSignal, bool]:
    if last_close <= 0:
        return signal, False
    entry_v = parse_price(signal.entry_price)
    if entry_v is None:
        return signal, False

    drift_pct = abs(entry_v - last_close) / last_close * 100.0
    if drift_pct <= max_drift_pct:
        return signal, False

    delta = last_close - entry_v
    sl_v = parse_price(signal.stop_loss)
    tp3_v = parse_price(signal.tp3) or parse_price(signal.take_profit)
    res_v = parse_price(signal.resistance_level)
    sup_v = parse_price(signal.support_level)

    new_entry = last_close
    new_sl = (sl_v + delta) if sl_v is not None else (
        last_close * (0.996 if signal.decision == "BUY" else 1.004)
    )
    new_tp3 = (tp3_v + delta) if tp3_v is not None else (
        last_close * (1.012 if signal.decision == "BUY" else 0.988)
    )
    new_tp1 = new_entry + (new_tp3 - new_entry) * (1.0 / 3.0)
    new_tp2 = new_entry + (new_tp3 - new_entry) * (2.0 / 3.0)

    adjusted = signal.model_copy(
        update={
            "entry_price": format_price(new_entry),
            "stop_loss": format_price(new_sl),
            "tp1": format_price(new_tp1),
            "tp2": format_price(new_tp2),
            "tp3": format_price(new_tp3),
            "take_profit": format_price(new_tp3),
            "resistance_level": format_price(res_v + delta) if res_v is not None else signal.resistance_level,
            "support_level": format_price(sup_v + delta) if sup_v is not None else signal.support_level,
            "reason": f"{signal.reason} (لائیو رینج {format_price(last_close)} کے مطابق Auto-Synced)",
        }
    )
    return adjusted, True


def generate_with_fallback(client, contents, config=None):
    last_error = None
    for model_name in MODELS:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except errors.ServerError as e:
                last_error = e
                time.sleep(1.2 * (attempt + 1))
            except errors.ClientError as e:
                if getattr(e, "code", None) == 404 or "404" in str(e):
                    last_error = e
                    break
                raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("تمام ماڈلز پر درخواست ناکام رہی۔")


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return (100 - (100 / (1 + rs))).fillna(50)


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["rsi_14"] = compute_rsi(df["close"], 14)
    return df


def detect_smc_engine(df: pd.DataFrame) -> dict:
    engine = {
        "structure": "Range / Sideways",
        "swing_highs": [],
        "swing_lows": [],
        "eq_highs": [],
        "eq_lows": [],
        "fvgs": [],
        "order_blocks": [],
        "sweeps": [],
        "structure_breaks": [],
    }
    if len(df) < 12:
        return engine

    recent = df.tail(120).reset_index(drop=True)
    n = len(recent)
    price_scale = max(float(recent["close"].mean()), 1e-9)
    eq_tol = price_scale * 0.0008

    for i in range(2, n - 2):
        h, l = float(recent.loc[i, "high"]), float(recent.loc[i, "low"])
        if h >= float(recent.loc[i - 1, "high"]) and h >= float(recent.loc[i - 2, "high"]) and h >= float(recent.loc[i + 1, "high"]) and h >= float(recent.loc[i + 2, "high"]):
            engine["swing_highs"].append({"idx": i, "price": h})
        if l <= float(recent.loc[i - 1, "low"]) and l <= float(recent.loc[i - 2, "low"]) and l <= float(recent.loc[i + 1, "low"]) and l <= float(recent.loc[i + 2, "low"]):
            engine["swing_lows"].append({"idx": i, "price": l})

    shs, sls = engine["swing_highs"], engine["swing_lows"]
    for i in range(len(shs)):
        for j in range(i + 1, len(shs)):
            if abs(shs[i]["price"] - shs[j]["price"]) <= eq_tol:
                engine["eq_highs"].append({"x0": shs[i]["idx"], "x1": n - 1, "price": (shs[i]["price"] + shs[j]["price"]) / 2})
                break
    for i in range(len(sls)):
        for j in range(i + 1, len(sls)):
            if abs(sls[i]["price"] - sls[j]["price"]) <= eq_tol:
                engine["eq_lows"].append({"x0": sls[i]["idx"], "x1": n - 1, "price": (sls[i]["price"] + sls[j]["price"]) / 2})
                break

    for i in range(2, n):
        p2h, p2l = float(recent.loc[i - 2, "high"]), float(recent.loc[i - 2, "low"])
        ch, cl = float(recent.loc[i, "high"]), float(recent.loc[i, "low"])
        if cl > p2h:
            engine["fvgs"].append({"type": "Bullish FVG", "x0": i - 1, "x1": n - 1, "bottom": p2h, "top": cl})
        elif ch < p2l:
            engine["fvgs"].append({"type": "Bearish FVG", "x0": i - 1, "x1": n - 1, "bottom": ch, "top": p2l})

    bodies = (recent["close"] - recent["open"]).abs()
    avg_body = float(bodies.tail(25).mean()) or 1e-9
    for i in range(1, n - 1):
        po, pc = float(recent.loc[i, "open"]), float(recent.loc[i, "close"])
        no, nc = float(recent.loc[i + 1, "open"]), float(recent.loc[i + 1, "close"])
        imp = abs(nc - no)
        if nc > no and imp > avg_body * 1.55 and pc < po:
            engine["order_blocks"].append({"type": "Bullish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])})
        elif nc < no and imp > avg_body * 1.55 and pc > po:
            engine["order_blocks"].append({"type": "Bearish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])})

    for i in range(3, n):
        ch, cl, cc = float(recent.loc[i, "high"]), float(recent.loc[i, "low"]), float(recent.loc[i, "close"])
        ph = [s["price"] for s in shs if s["idx"] < i]
        pl = [s["price"] for s in sls if s["idx"] < i]
        if ph and ch > max(ph[-2:]) and cc < max(ph[-2:]):
            engine["sweeps"].append({"type": "BUY-SIDE SWEEP", "idx": i, "price": ch, "dir": "down"})
        if pl and cl < min(pl[-2:]) and cc > min(pl[-2:]):
            engine["sweeps"].append({"type": "SELL-SIDE SWEEP", "idx": i, "price": cl, "dir": "up"})

    trend = "range"
    last_sh = shs[-2]["price"] if len(shs) >= 2 else None
    last_sl = sls[-2]["price"] if len(sls) >= 2 else None
    for i in range(4, n):
        cc, pc = float(recent.loc[i, "close"]), float(recent.loc[i - 1, "close"])
        if last_sh is not None and pc <= last_sh < cc:
            engine["structure_breaks"].append({"label": f"Bull {'CHoCH' if trend == 'bear' else 'BOS'}", "idx": i, "price": last_sh, "dir": "up"})
            trend = "bull"
        elif last_sl is not None and pc >= last_sl > cc:
            engine["structure_breaks"].append({"label": f"Bear {'CHoCH' if trend == 'bull' else 'BOS'}", "idx": i, "price": last_sl, "dir": "down"})
            trend = "bear"

    if trend == "bull":
        engine["structure"] = "Bullish (BOS / CHoCH)"
    elif trend == "bear":
        engine["structure"] = "Bearish (BOS / CHoCH)"

    for k in ["swing_highs", "swing_lows", "fvgs", "order_blocks", "sweeps", "structure_breaks"]:
        engine[k] = engine[k][-4:]
    engine["eq_highs"] = engine["eq_highs"][-2:]
    engine["eq_lows"] = engine["eq_lows"][-2:]
    return engine


def _parse_klines_df(raw: list) -> pd.DataFrame:
    df = pd.DataFrame(
        raw,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    return enrich_indicators(df)


@st.cache_data(ttl=6)
def fetch_twelvedata_klines(symbol: str, interval: str, api_key: str, outputsize: int = 120) -> pd.DataFrame:
    td_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
    resp = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": symbol, "interval": td_map.get(interval, "15min"), "outputsize": outputsize, "apikey": api_key},
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(payload.get("message", "Twelve Data خالی ہے۔"))
    df = pd.DataFrame(values)
    df["time"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("time").reset_index(drop=True)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return enrich_indicators(df)


@st.cache_data(ttl=5)
def fetch_binance_futures_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    resp = requests.get(
        "https://fapi.binance.com/fapi/v1/klines",
        params={"symbol": symbol.strip().upper(), "interval": interval, "limit": limit},
        timeout=8,
    )
    resp.raise_for_status()
    return _parse_klines_df(resp.json())


@st.cache_data(ttl=5)
def fetch_binance_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    symbol = symbol.strip().upper()
    last_err = None
    for url in ["https://api.binance.com/api/v3/klines", "https://data-api.binance.vision/api/v3/klines"]:
        try:
            resp = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=8)
            resp.raise_for_status()
            return _parse_klines_df(resp.json())
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Binance ڈیٹا نہیں مل سکا: {last_err}")


@st.cache_data(ttl=120)
def fetch_stooq_history(code: str) -> pd.DataFrame:
    resp = requests.get(f"https://stooq.com/q/d/l/?s={code.lower()}&i=d", timeout=10)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    if df.empty or "Close" not in df.columns:
        raise ValueError("Stooq ڈیٹا دستیاب نہیں ہے۔")
    df = df.dropna(subset=["Close"]).tail(120).copy()
    df["time"] = pd.to_datetime(df["Date"])
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return enrich_indicators(df)


def fetch_market_data(kind: str, code: str, timeframe: str) -> tuple[pd.DataFrame, str, bool]:
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if kind == "mt5_gold":
        if td_key:
            try:
                return fetch_twelvedata_klines("XAU/USD", timeframe, td_key, 120), "Twelve Data XAU/USD (Live)", False
            except Exception:
                pass
        try:
            return fetch_binance_klines("PAXGUSDT", timeframe, limit=120), "Binance PAXG/USDT (Proxy)", True
        except Exception:
            return fetch_stooq_history("XAUUSD"), "Stooq Daily (Fallback)", True
    if kind == "futures":
        try:
            return fetch_binance_futures_klines(code, timeframe, limit=120), "Binance Futures (Live)", False
        except Exception:
            if code == "XAUUSDT":
                return fetch_binance_klines("PAXGUSDT", timeframe, limit=120), "Binance PAXG (Proxy)", True
            raise
    if kind == "crypto":
        return fetch_binance_klines(code, timeframe, limit=120), "Binance Spot (Live)", False
    if kind == "metal_fx":
        if td_key and code in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY"):
            pair = f"{code[:3]}/{code[3:]}"
            try:
                return fetch_twelvedata_klines(pair, timeframe, td_key, 120), f"Twelve Data {pair} (Live)", False
            except Exception:
                pass
        return fetch_stooq_history(code), "Stooq Daily (Fallback)", True
    raise ValueError("نامعلوم مارکیٹ۔")


def render_scan_chart(df: pd.DataFrame, smc: dict, signal_obj, display_name: str, timeframe: str, kind: str, code: str):
    view_df = df.tail(45).reset_index(drop=True)
    n = len(view_df)
    x_idx = list(range(n))
    x_labels = view_df["time"].dt.strftime("%H:%M").tolist()

    last_row = view_df.iloc[-1]
    last_close = float(last_row["close"])
    dec = price_decimals(last_close)
    is_bull = last_close >= float(last_row["open"])
    p_col = "#22c55e" if is_bull else "#ef4444"

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=x_idx, open=view_df["open"], high=view_df["high"], low=view_df["low"], close=view_df["close"],
                increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                increasing_fillcolor="#22c55e", decreasing_fillcolor="#ef4444", whiskerwidth=0.25, showlegend=False,
            )
        ]
    )

    for fvg in smc.get("fvgs", [])[-2:]:
        x0, x1 = max(0, fvg["x0"] - (len(df.tail(120)) - n)), n - 1
        if x1 > x0:
            is_b = "Bullish" in fvg["type"]
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=fvg["bottom"], y1=fvg["top"],
                          fillcolor="rgba(45,212,191,0.14)" if is_b else "rgba(239,68,68,0.14)", line=dict(width=0))

    if signal_obj is not None:
        entry_v = parse_price(signal_obj.entry_price)
        sl_v = parse_price(signal_obj.stop_loss)
        tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, last_close)
        pip_size = get_pip_size(kind, code, last_close)
        for lbl, val, col in [
            ("ENTRY", entry_v, "#2dd4bf"),
            (f"SL ({price_to_pips(entry_v, sl_v, pip_size):.1f}p)", sl_v, "#ef4444"),
            (f"TP1 ({price_to_pips(entry_v, tp1_v, pip_size):.1f}p)", tp1_v, "#86efac"),
            (f"TP2 ({price_to_pips(entry_v, tp2_v, pip_size):.1f}p)", tp2_v, "#4ade80"),
            (f"TP3 ({price_to_pips(entry_v, tp3_v, pip_size):.1f}p)", tp3_v, "#16a34a"),
        ]:
            if val is not None:
                fig.add_hline(y=val, line_dash="dash", line_width=1.2, line_color=col,
                              annotation_text=f"{lbl} {val:.{dec}f}", annotation_position="top left")

    fig.add_hline(y=last_close, line_dash="dot", line_width=1.2, line_color="#2dd4bf")
    fig.add_annotation(x=n - 1, y=last_close, xref="x", yref="y", text=f"{last_close:.{dec}f}",
                       xanchor="left", xshift=6, showarrow=False, bgcolor=p_col, font=dict(color="#fff", size=11), borderpad=3)

    tick_step = max(1, n // 4)
    tick_vals = x_idx[::tick_step]
    fig.update_layout(
        uirevision=f"{kind}:{code}:{timeframe}",
        xaxis_rangeslider_visible=False, dragmode="zoom", height=360,
        paper_bgcolor="#071212", plot_bgcolor="#071212",
        margin=dict(l=4, r=85, t=10, b=28), showlegend=False,
    )
    fig.update_xaxes(tickmode="array", tickvals=tick_vals, ticktext=[x_labels[i] for i in tick_vals],
                     gridcolor="rgba(45,212,191,0.08)", tickfont=dict(color="#94a3b8", size=10), fixedrange=False)
    fig.update_yaxes(side="right", tickformat=f".{dec}f", gridcolor="rgba(45,212,191,0.08)",
                     tickfont=dict(color="#e2e8f0", size=10), fixedrange=False)
    plotly_chart_compat(fig, config={"displayModeBar": False, "scrollZoom": True})


def render_scan_cards(signal: TradeSignal, last_close: float, kind: str, code: str, was_adjusted: bool):
    entry_v = parse_price(signal.entry_price) or last_close
    sl_v = parse_price(signal.stop_loss)
    tp1_v, tp2_v, tp3_v = compute_three_tps(signal, last_close)
    pip_size = get_pip_size(kind, code, last_close)

    sl_pips = price_to_pips(entry_v, sl_v, pip_size)
    tp1_pips = price_to_pips(entry_v, tp1_v, pip_size)
    tp2_pips = price_to_pips(entry_v, tp2_v, pip_size)
    tp3_pips = price_to_pips(entry_v, tp3_v, pip_size)

    dir_cls = "hero-dir-up" if signal.decision == "BUY" else ("hero-dir-down" if signal.decision == "SELL" else "hero-dir-wait")
    dir_txt = "UP ▲" if signal.decision == "BUY" else ("DOWN ▼" if signal.decision == "SELL" else "WAIT ◆")
    conf = max(1, min(99, int(signal.confidence_pct)))

    st.markdown(
        f"""
        <div class="scan-card">
            <div class="card-row">
                <div class="{dir_cls}">{dir_txt}</div>
                <div class="hero-conf">{conf}%<div class="card-sub" style="text-align:right;">Confidence</div></div>
            </div>
        </div>
        <div class="scan-card">
            <div class="card-row">
                <div><div class="card-label">Key Levels</div><div class="card-sub">Resistance / Support</div></div>
                <div style="text-align:right;">
                    <div class="card-val-green">R {signal.resistance_level}</div>
                    <div class="card-val-red">S {signal.support_level}</div>
                </div>
            </div>
        </div>
        <div class="scan-card">
            <div class="card-row">
                <div><div class="card-label">Entry Zone</div><div class="card-sub">Live synced entry</div></div>
                <div class="card-val-cyan">{format_price(entry_v)}</div>
            </div>
        </div>
        <div class="scan-card">
            <div class="card-row">
                <div><div class="card-label">TP1 (1/3)</div><div class="card-sub">{tp1_pips:.1f} pips</div></div>
                <div class="card-val-green">{format_price(tp1_v)}</div>
            </div>
            <hr style="border-color:rgba(255,255,255,0.07);margin:8px 0;">
            <div class="card-row">
                <div><div class="card-label">TP2 (2/3)</div><div class="card-sub">{tp2_pips:.1f} pips</div></div>
                <div class="card-val-green">{format_price(tp2_v)}</div>
            </div>
            <hr style="border-color:rgba(255,255,255,0.07);margin:8px 0;">
            <div class="card-row">
                <div><div class="card-label">TP3 Final (3/3)</div><div class="card-sub">{tp3_pips:.1f} pips · {signal.risk_reward}</div></div>
                <div class="card-val-green">{format_price(tp3_v)}</div>
            </div>
        </div>
        <div class="sl-card">
            <div class="card-row">
                <div><div class="card-label">Invalidation (1 SL)</div><div class="card-sub">{sl_pips:.1f} pips stop loss</div></div>
                <div class="card-val-red">{format_price(sl_v)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if was_adjusted:
        st.caption("🔄 رینج لائیو مارکیٹ سے پیچھے تھی، اس لیے Auto-Synced کر دی گئی ہے۔")
    st.caption(f"SMC: {signal.market_structure} | {signal.reason}")


@st.cache_data(ttl=25)
def cached_ai_analysis(cache_key: str, api_key: str, prompt_text: str) -> dict:
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
    response = generate_with_fallback(client, contents=[prompt_text], config=config)
    signal = response.parsed
    if signal is None and response.text:
        signal = TradeSignal.model_validate_json(response.text)
    if signal is None:
        raise ValueError("سگنل پارس نہیں ہو سکا۔")
    return signal.model_dump()


def analyze_image_signal(client, contents):
    config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
    response = generate_with_fallback(client, contents=contents, config=config)
    signal = response.parsed
    if signal is None and response.text:
        signal = TradeSignal.model_validate_json(response.text)
    return signal


api_key = st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

st.markdown(
    """
    <div class="scan-header">
        <div class="scan-title">Chart AI Scan</div>
        <div class="live-pill">LIVE STREAM</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_upload = st.tabs(["📡 Live Stream Scan", "📷 Upload Chart"])

with tab_live:
    c1, c2, c3 = st.columns([2, 1, 1])
    selected_label = c1.selectbox("Pair", list(MARKET_ASSETS.keys()), index=0)
    timeframe = c2.selectbox("TF", TIMEFRAMES, index=2)
    live_stream = c3.toggle("Stream (8s)", value=True)

    kind, code = MARKET_ASSETS[selected_label]
    try:
        df, source_name, is_fallback = fetch_market_data(kind, code, timeframe)
    except Exception as e:
        st.error(f"ڈیٹا نہیں مل سکا: {e}")
        st.stop()

    last_row = df.iloc[-1]
    last_close = float(last_row["close"])
    last_time = str(last_row["time"])
    dec = price_decimals(last_close)

    st.caption(f"{'⚠️' if is_fallback else '🟢'} {source_name} · `{last_time}` · **{last_close:.{dec}f}**")

    smc = detect_smc_engine(df)
    signal_obj = None
    was_adjusted = False

    if api_key:
        price_bucket = round(last_close, 1 if last_close >= 100 else 3)
        cache_key = f"{kind}:{code}:{source_name}:{timeframe}:{last_time}:{price_bucket}"
        recent_df = df.tail(25)
        recent_rows = recent_df[["time", "open", "high", "low", "close", "rsi_14"]].assign(time=lambda x: x["time"].astype(str)).to_dict(orient="records")
        prompt = (
            f"Analyze {selected_label} ({timeframe}, {source_name}) with SMC.\n"
            f"LIVE PRICE: {last_close:.{dec}f}. Recent range: {recent_df['low'].min():.{dec}f} - {recent_df['high'].max():.{dec}f}.\n"
            f"entry_price MUST be within ±1.0% of {last_close:.{dec}f}. Return BUY/SELL/WAIT, confidence_pct, "
            f"resistance_level, support_level, entry_price, stop_loss, tp1, tp2, tp3, take_profit, risk_reward, "
            f"market_structure, liquidity_zone, fvg_zone, order_block, and short Urdu reason.\nData: {recent_rows}"
        )
        try:
            sig_dict = cached_ai_analysis(cache_key, api_key, prompt)
            raw_sig = TradeSignal.model_validate(sig_dict)
            signal_obj, was_adjusted = align_signal_to_live_price(raw_sig, last_close, max_drift_pct=1.0)
        except Exception as e:
            st.warning(f"AI فی الحال دستیاب نہیں ({e})؛ لائیو چارٹ چل رہا ہے۔")

    col_chart, col_cards = st.columns([1.25, 1])
    with col_chart:
        render_scan_chart(df, smc, signal_obj, selected_label, timeframe, kind, code)
    with col_cards:
        if signal_obj is not None:
            render_scan_cards(signal_obj, last_close, kind, code, was_adjusted)
        else:
            st.info("لائیو ڈیٹا لوڈ ہو چکا ہے؛ AI سگنل کے لیے درست GEMINI_API_KEY چیک کریں۔")

    if live_stream:
        time.sleep(8)
        st.rerun()

with tab_upload:
    st.markdown('<div class="scan-card"><div class="card-label">Upload Chart</div><div class="card-sub">Camera یا Gallery سے چارٹ کی تصویر لیں</div></div>', unsafe_allow_html=True)
    mode = st.radio("سورس", ["Gallery", "Camera"], horizontal=True)
    uploaded = st.camera_input("چارٹ کی تصویر لیں") if mode == "Camera" else st.file_uploader("تصویر منتخب کریں", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is not None:
        image_compat(uploaded, caption="Chart Scan")
        if st.button("Scan Chart", type="primary") and client:
            contents = [
                types.Part.from_bytes(data=uploaded.getvalue(), mime_type=uploaded.type or "image/png"),
                "Analyze this trading chart with SMC and return BUY/SELL/WAIT, confidence_pct, resistance_level, support_level, entry_price, stop_loss, tp1, tp2, tp3, take_profit, risk_reward, market_structure, liquidity_zone, fvg_zone, order_block, and short Urdu reason.",
            ]
            try:
                sig = analyze_image_signal(client, contents)
                if sig:
                    ref_price = parse_price(sig.entry_price) or 0.0
                    render_scan_cards(sig, ref_price, "mt5_gold", "XAU/USD", False)
            except Exception as e:
                st.error(f"اسکین ناکام: {e}")
