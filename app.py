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

st.set_page_config(page_title="AI Trading Signal Analyzer", layout="wide")
st.title("AI Trading Signal Analyzer")
st.caption(
    "تیز لائیو فیڈ + 3-TP رسک مینجمنٹ + MT5 زوم چارٹ + آٹو SMC مارکنگ + AI سگنل"
)

st.markdown(
    """
    <style>
    .stPlotlyChart, .js-plotly-plot, .plot-container, .svg-container {
        touch-action: pan-x pan-y pinch-zoom !important;
        overscroll-behavior: contain !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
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
    "BNB/USDT (BNB)": ("crypto", "BNBUSDT"),
    "XRP/USDT (Ripple)": ("crypto", "XRPUSDT"),
    "ADA/USDT (Cardano)": ("crypto", "ADAUSDT"),
    "DOGE/USDT (Dogecoin)": ("crypto", "DOGEUSDT"),
    "TRX/USDT (TRON)": ("crypto", "TRXUSDT"),
    "TON/USDT (Toncoin)": ("crypto", "TONUSDT"),
    "LINK/USDT (Chainlink)": ("crypto", "LINKUSDT"),
    "AVAX/USDT (Avalanche)": ("crypto", "AVAXUSDT"),
    "DOT/USDT (Polkadot)": ("crypto", "DOTUSDT"),
    "LTC/USDT (Litecoin)": ("crypto", "LTCUSDT"),
    "SUI/USDT (Sui)": ("crypto", "SUIUSDT"),
    "EUR/USD (Euro / US Dollar)": ("metal_fx", "EURUSD"),
    "GBP/USD (British Pound / USD)": ("metal_fx", "GBPUSD"),
    "USD/JPY (US Dollar / Yen)": ("metal_fx", "USDJPY"),
    "USD/CHF (US Dollar / Franc)": ("metal_fx", "USDCHF"),
    "AUD/USD (Aussie / US Dollar)": ("metal_fx", "AUDUSD"),
    "USD/CAD (US Dollar / CAD)": ("metal_fx", "USDCAD"),
    "USD/PKR (US Dollar / PKR)": ("fx_rate", "PKR"),
    "USD/AED (US Dollar / AED)": ("fx_rate", "AED"),
    "USD/SAR (US Dollar / SAR)": ("fx_rate", "SAR"),
}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]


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


def format_price(price: float) -> str:
    return f"{price:.{price_decimals(price)}f}"


def compute_three_tps(
    signal_obj: TradeSignal, last_close: float
) -> tuple[float | None, float | None, float | None]:
    entry = parse_price(signal_obj.entry_price) or last_close
    sl = parse_price(signal_obj.stop_loss)

    tp1 = parse_price(signal_obj.tp1)
    tp2 = parse_price(signal_obj.tp2)
    tp3 = parse_price(signal_obj.tp3) or parse_price(signal_obj.take_profit)

    if sl is not None and entry != sl:
        risk_dist = abs(entry - sl)
        direction = (
            1.0
            if signal_obj.decision == "BUY"
            else -1.0
            if signal_obj.decision == "SELL"
            else (1.0 if entry > sl else -1.0)
        )
        if tp3 is None:
            tp3 = entry + direction * risk_dist * 3.0
        if tp2 is None:
            tp2 = entry + (tp3 - entry) * (2.0 / 3.0)
        if tp1 is None:
            tp1 = entry + (tp3 - entry) * (1.0 / 3.0)
    elif tp3 is not None and tp1 is None and tp2 is None:
        tp1 = entry + (tp3 - entry) * (1.0 / 3.0)
        tp2 = entry + (tp3 - entry) * (2.0 / 3.0)

    return tp1, tp2, tp3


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
                time.sleep(1.5 * (attempt + 1))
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
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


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
        h = float(recent.loc[i, "high"])
        l = float(recent.loc[i, "low"])
        if (
            h >= float(recent.loc[i - 1, "high"])
            and h >= float(recent.loc[i - 2, "high"])
            and h >= float(recent.loc[i + 1, "high"])
            and h >= float(recent.loc[i + 2, "high"])
        ):
            engine["swing_highs"].append({"idx": i, "price": h})
        if (
            l <= float(recent.loc[i - 1, "low"])
            and l <= float(recent.loc[i - 2, "low"])
            and l <= float(recent.loc[i + 1, "low"])
            and l <= float(recent.loc[i + 2, "low"])
        ):
            engine["swing_lows"].append({"idx": i, "price": l})

    shs = engine["swing_highs"]
    for i in range(len(shs)):
        for j in range(i + 1, len(shs)):
            if abs(shs[i]["price"] - shs[j]["price"]) <= eq_tol:
                engine["eq_highs"].append(
                    {
                        "x0": shs[i]["idx"],
                        "x1": n - 1,
                        "price": (shs[i]["price"] + shs[j]["price"]) / 2,
                    }
                )
                break

    sls = engine["swing_lows"]
    for i in range(len(sls)):
        for j in range(i + 1, len(sls)):
            if abs(sls[i]["price"] - sls[j]["price"]) <= eq_tol:
                engine["eq_lows"].append(
                    {
                        "x0": sls[i]["idx"],
                        "x1": n - 1,
                        "price": (sls[i]["price"] + sls[j]["price"]) / 2,
                    }
                )
                break

    for i in range(2, n):
        prev2_h = float(recent.loc[i - 2, "high"])
        prev2_l = float(recent.loc[i - 2, "low"])
        curr_l = float(recent.loc[i, "low"])
        curr_h = float(recent.loc[i, "high"])
        if curr_l > prev2_h:
            engine["fvgs"].append(
                {
                    "type": "Bullish FVG",
                    "x0": i - 1,
                    "x1": n - 1,
                    "bottom": prev2_h,
                    "top": curr_l,
                }
            )
        elif curr_h < prev2_l:
            engine["fvgs"].append(
                {
                    "type": "Bearish FVG",
                    "x0": i - 1,
                    "x1": n - 1,
                    "bottom": curr_h,
                    "top": prev2_l,
                }
            )

    bodies = (recent["close"] - recent["open"]).abs()
    avg_body = float(bodies.tail(25).mean()) or 1e-9
    for i in range(1, n - 1):
        prev_o, prev_c = float(recent.loc[i, "open"]), float(recent.loc[i, "close"])
        next_o, next_c = float(recent.loc[i + 1, "open"]), float(recent.loc[i + 1, "close"])
        impulse = abs(next_c - next_o)
        if next_c > next_o and impulse > avg_body * 1.55 and prev_c < prev_o:
            engine["order_blocks"].append(
                {
                    "type": "Bullish OB",
                    "x0": i,
                    "x1": n - 1,
                    "bottom": float(recent.loc[i, "low"]),
                    "top": float(recent.loc[i, "high"]),
                }
            )
        elif next_c < next_o and impulse > avg_body * 1.55 and prev_c > prev_o:
            engine["order_blocks"].append(
                {
                    "type": "Bearish OB",
                    "x0": i,
                    "x1": n - 1,
                    "bottom": float(recent.loc[i, "low"]),
                    "top": float(recent.loc[i, "high"]),
                }
            )

    for i in range(3, n):
        c_h = float(recent.loc[i, "high"])
        c_l = float(recent.loc[i, "low"])
        c_c = float(recent.loc[i, "close"])
        prev_highs = [s["price"] for s in shs if s["idx"] < i]
        prev_lows = [s["price"] for s in sls if s["idx"] < i]
        if prev_highs:
            ref_h = max(prev_highs[-2:])
            if c_h > ref_h and c_c < ref_h:
                engine["sweeps"].append(
                    {"type": "BUY-SIDE SWEEP", "idx": i, "price": c_h, "dir": "down"}
                )
        if prev_lows:
            ref_l = min(prev_lows[-2:])
            if c_l < ref_l and c_c > ref_l:
                engine["sweeps"].append(
                    {"type": "SELL-SIDE SWEEP", "idx": i, "price": c_l, "dir": "up"}
                )

    trend = "range"
    last_sh = shs[-2]["price"] if len(shs) >= 2 else None
    last_sl = sls[-2]["price"] if len(sls) >= 2 else None
    for i in range(4, n):
        c_close = float(recent.loc[i, "close"])
        prev_close = float(recent.loc[i - 1, "close"])
        if last_sh is not None and prev_close <= last_sh < c_close:
            tag = "CHoCH" if trend == "bear" else "BOS"
            engine["structure_breaks"].append(
                {"label": f"Bull {tag}", "idx": i, "price": last_sh, "dir": "up"}
            )
            trend = "bull"
        elif last_sl is not None and prev_close >= last_sl > c_close:
            tag = "CHoCH" if trend == "bull" else "BOS"
            engine["structure_breaks"].append(
                {"label": f"Bear {tag}", "idx": i, "price": last_sl, "dir": "down"}
            )
            trend = "bear"

    if trend == "bull":
        engine["structure"] = "Bullish (BOS / CHoCH)"
    elif trend == "bear":
        engine["structure"] = "Bearish (BOS / CHoCH)"

    engine["swing_highs"] = engine["swing_highs"][-4:]
    engine["swing_lows"] = engine["swing_lows"][-4:]
    engine["eq_highs"] = engine["eq_highs"][-2:]
    engine["eq_lows"] = engine["eq_lows"][-2:]
    engine["fvgs"] = engine["fvgs"][-4:]
    engine["order_blocks"] = engine["order_blocks"][-4:]
    engine["sweeps"] = engine["sweeps"][-4:]
    engine["structure_breaks"] = engine["structure_breaks"][-4:]
    return engine


def _parse_klines_df(raw: list) -> pd.DataFrame:
    if not isinstance(raw, list) or not raw:
        raise ValueError("خالی ڈیٹا موصول ہوا۔")
    df = pd.DataFrame(
        raw,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    return enrich_indicators(df)


@st.cache_data(ttl=15)
def fetch_twelvedata_klines(
    symbol: str, interval: str, api_key: str, outputsize: int = 120
) -> pd.DataFrame:
    td_interval_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1day",
    }
    td_interval = td_interval_map.get(interval, "5min")
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": td_interval,
        "outputsize": outputsize,
        "apikey": api_key,
    }
    resp = requests.get(url, params=params, timeout=12)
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


@st.cache_data(ttl=10)
def fetch_binance_futures_klines(
    symbol: str, interval: str, limit: int = 120
) -> pd.DataFrame:
    symbol = symbol.strip().upper()
    url = "https://fapi.binance.com/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return _parse_klines_df(resp.json())


@st.cache_data(ttl=10)
def fetch_binance_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    symbol = symbol.strip().upper()
    endpoints = [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
    ]
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    last_err = None
    for url in endpoints:
        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return _parse_klines_df(resp.json())
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Binance ڈیٹا نہیں مل سکا: {last_err}")


@st.cache_data(ttl=300)
def fetch_stooq_history(code: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={code.lower()}&i=d"
    resp = requests.get(url, timeout=12)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    if df.empty or "Close" not in df.columns:
        raise ValueError("Stooq ڈیٹا دستیاب نہیں ہے۔")
    df = df.dropna(subset=["Close"]).tail(120).copy()
    df["time"] = pd.to_datetime(df["Date"])
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return enrich_indicators(df)


@st.cache_data(ttl=300)
def fetch_usd_fx_rate(currency_code: str) -> pd.DataFrame:
    url = "https://open.er-api.com/v6/latest/USD"
    resp = requests.get(url, timeout=12)
    resp.raise_for_status()
    data = resp.json()
    rates = data.get("rates", {})
    code = currency_code.upper()
    if code not in rates:
        raise ValueError(f"{code} ریٹ دستیاب نہیں ہے۔")
    rate = float(rates[code])
    now = pd.Timestamp.utcnow().tz_localize(None)
    df = pd.DataFrame(
        [
            {
                "time": now,
                "open": rate,
                "high": rate,
                "low": rate,
                "close": rate,
                "volume": 0.0,
            }
        ]
    )
    return enrich_indicators(df)


def fetch_market_data(
    kind: str, code: str, timeframe: str
) -> tuple[pd.DataFrame, str, bool]:
    """واپسی: (df, source_name, is_fallback_warning)"""
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if kind == "mt5_gold":
        if td_key:
            try:
                return (
                    fetch_twelvedata_klines("XAU/USD", timeframe, td_key, 120),
                    "Twelve Data XAU/USD (Live)",
                    False,
                )
            except Exception:
                pass
        try:
            return (
                fetch_binance_klines("PAXGUSDT", timeframe, limit=120),
                "Binance PAXG/USDT (Gold Proxy Fallback)",
                True,
            )
        except Exception:
            return (
                fetch_stooq_history("XAUUSD"),
                "Stooq XAU/USD Daily (Delayed Fallback)",
                True,
            )
    if kind == "futures":
        try:
            return (
                fetch_binance_futures_klines(code, timeframe, limit=120),
                "Binance Futures (Live)",
                False,
            )
        except Exception:
            if code == "XAUUSDT":
                return (
                    fetch_binance_klines("PAXGUSDT", timeframe, limit=120),
                    "Binance PAXG Spot (XAUUSDT Fallback)",
                    True,
                )
            raise
    if kind == "crypto":
        return fetch_binance_klines(code, timeframe, limit=120), "Binance Spot (Live)", False
    if kind == "metal_fx":
        if td_key and code in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"):
            pair = f"{code[:3]}/{code[3:]}"
            try:
                return (
                    fetch_twelvedata_klines(pair, timeframe, td_key, 120),
                    f"Twelve Data {pair} (Live)",
                    False,
                )
            except Exception:
                pass
        return fetch_stooq_history(code), "Stooq Daily (Delayed)", True
    if kind == "fx_rate":
        return fetch_usd_fx_rate(code), "Open ER-API (USD Spot)", False
    raise ValueError("نامعلوم مارکیٹ قسم۔")


def render_risk_manager(signal_obj, last_close: float, kind: str):
    st.markdown("### رسک مینجمنٹ (3-TP پارشل پرافٹ)")
    r1, r2, r3, r4 = st.columns(4)
    balance = r1.number_input("اکاؤنٹ بیلنس ($)", min_value=10.0, value=1000.0, step=50.0)
    risk_pct = r2.number_input("رسک % (Risk)", min_value=0.1, max_value=20.0, value=1.0, step=0.25)
    target_rr = r3.number_input("فائنل ٹارگٹ R:R", min_value=0.5, max_value=10.0, value=3.0, step=0.25)
    contract_size = r4.number_input(
        "کانٹریکٹ / یونٹ سائز",
        min_value=1.0,
        value=100.0 if kind in ("mt5_gold", "metal_fx") else 1.0,
        step=1.0,
    )

    risk_amount = balance * (risk_pct / 100.0)
    entry_val = parse_price(signal_obj.entry_price) if signal_obj else last_close
    sl_val = parse_price(signal_obj.stop_loss) if signal_obj else None

    if signal_obj is not None:
        tp1, tp2, tp3 = compute_three_tps(signal_obj, last_close)
    else:
        tp1 = tp2 = tp3 = None

    sl_dist = abs(entry_val - sl_val) if (entry_val is not None and sl_val is not None) else 0.0
    est_lots = (risk_amount / (sl_dist * contract_size)) if sl_dist > 0 else 0.0

    weights = (0.40, 0.35, 0.25)
    tp_vals = [tp1, tp2, tp3]
    tp_profits = []
    for idx, tp_v in enumerate(tp_vals):
        if tp_v is not None and sl_dist > 0 and entry_val is not None:
            rr_i = abs(tp_v - entry_val) / sl_dist
            tp_profits.append(risk_amount * weights[idx] * rr_i)
        else:
            rr_i = target_rr * ((idx + 1) / 3.0)
            tp_profits.append(risk_amount * weights[idx] * rr_i)

    total_profit = sum(tp_profits)
    total_reward_pct = (total_profit / balance) * 100.0 if balance > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("رسک (Risk)", f"-${risk_amount:.2f}", f"-{risk_pct:.2f}%")
    k2.metric("کل منافع (TP1+TP2+TP3)", f"+${total_profit:.2f}", f"+{total_reward_pct:.2f}%")
    k3.metric("SL فاصلہ", f"{sl_dist:.4g}" if sl_dist > 0 else "N/A")
    k4.metric("اندازاً Lot / Units", f"{est_lots:.2f}" if est_lots > 0 else "N/A")

    t1, t2, t3 = st.columns(3)
    t1.success(
        f"**TP1 (40% کلوز):** {format_price(tp1) if tp1 is not None else 'N/A'}  |  +${tp_profits[0]:.2f}"
    )
    t2.info(
        f"**TP2 (35% کلوز):** {format_price(tp2) if tp2 is not None else 'N/A'}  |  +${tp_profits[1]:.2f}"
    )
    t3.warning(
        f"**TP3 فائنل (25% کلوز):** {format_price(tp3) if tp3 is not None else 'N/A'}  |  +${tp_profits[2]:.2f}"
    )


def render_mt5_touch_chart(
    df: pd.DataFrame,
    smc: dict,
    signal_obj,
    display_name: str,
    timeframe: str,
    layers: dict,
    focus_candles: int,
    custom_lines: list[dict],
    zoom_factor: float | None,
    chart_key: str,
):
    if len(df) <= 1:
        st.info("اس جوڑے کے لیے صرف اسپاٹ ریٹ دستیاب ہے، کینڈل چارٹ نہیں۔")
        return

    total_df = df.tail(120).reset_index(drop=True)
    n_total = len(total_df)
    window_size = max(10, min(n_total, int(focus_candles)))
    offset = max(0, n_total - window_size)
    view_df = total_df.iloc[offset:].reset_index(drop=True)
    n = len(view_df)

    x_idx = list(range(n))
    x_labels = view_df["time"].dt.strftime("%H:%M").tolist()

    last_row = view_df.iloc[-1]
    last_close = float(last_row["close"])
    dec = price_decimals(last_close)
    is_bull_last = last_close >= float(last_row["open"])
    price_color = "#22b573" if is_bull_last else "#e5484d"

    st.markdown(
        f"<div style='font-family:monospace;font-size:13px;color:#cbd5e1;margin-bottom:6px;'>"
        f"<b>{display_name}</b> · {timeframe} &nbsp; "
        f"O <span style='color:#f8fafc'>{last_row['open']:.{dec}f}</span> "
        f"H <span style='color:#f8fafc'>{last_row['high']:.{dec}f}</span> "
        f"L <span style='color:#f8fafc'>{last_row['low']:.{dec}f}</span> "
        f"C <span style='color:{price_color}'>{last_close:.{dec}f}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=x_idx,
                open=view_df["open"],
                high=view_df["high"],
                low=view_df["low"],
                close=view_df["close"],
                text=x_labels,
                increasing_line_color="#22b573",
                decreasing_line_color="#e5484d",
                increasing_fillcolor="#22b573",
                decreasing_fillcolor="#e5484d",
                whiskerwidth=0.25,
                showlegend=False,
            )
        ]
    )

    if layers.get("fvg", True):
        for fvg in smc.get("fvgs", []):
            x0 = max(0, fvg["x0"] - offset)
            x1 = min(n - 1, fvg["x1"] - offset)
            if x1 <= x0:
                continue
            is_bull = "Bullish" in fvg["type"]
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=x1,
                y0=fvg["bottom"],
                y1=fvg["top"],
                fillcolor="rgba(34, 181, 115, 0.16)" if is_bull else "rgba(229, 72, 77, 0.16)",
                line=dict(width=0),
            )
            fig.add_annotation(
                x=x1,
                y=(fvg["top"] + fvg["bottom"]) / 2,
                text="FVG",
                xanchor="left",
                showarrow=False,
                font=dict(size=9, color="#6ee7b7" if is_bull else "#fca5a5"),
            )

    if layers.get("ob", True):
        for ob in smc.get("order_blocks", []):
            x0 = max(0, ob["x0"] - offset)
            x1 = min(n - 1, ob["x1"] - offset)
            if x1 <= x0:
                continue
            is_bull = "Bullish" in ob["type"]
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=x1,
                y0=ob["bottom"],
                y1=ob["top"],
                fillcolor="rgba(56, 189, 248, 0.11)" if is_bull else "rgba(251, 146, 60, 0.12)",
                line=dict(width=1, dash="dot", color="#38bdf8" if is_bull else "#fb923c"),
            )
            fig.add_annotation(
                x=x0,
                y=ob["top"] if is_bull else ob["bottom"],
                text="OB",
                xanchor="left",
                yanchor="bottom" if is_bull else "top",
                showarrow=False,
                font=dict(size=9, color="#7dd3fc" if is_bull else "#fdba74"),
            )

    if layers.get("liq", True):
        for eq in smc.get("eq_highs", []):
            x0 = max(0, eq["x0"] - offset)
            fig.add_shape(
                type="line",
                x0=x0,
                x1=n - 1,
                y0=eq["price"],
                y1=eq["price"],
                line=dict(width=1, dash="dash", color="rgba(250, 204, 21, 0.65)"),
            )
            fig.add_annotation(
                x=x0,
                y=eq["price"],
                text="EQH",
                xanchor="left",
                yanchor="bottom",
                showarrow=False,
                font=dict(size=9, color="#fde047"),
            )
        for eq in smc.get("eq_lows", []):
            x0 = max(0, eq["x0"] - offset)
            fig.add_shape(
                type="line",
                x0=x0,
                x1=n - 1,
                y0=eq["price"],
                y1=eq["price"],
                line=dict(width=1, dash="dash", color="rgba(167, 139, 250, 0.65)"),
            )
            fig.add_annotation(
                x=x0,
                y=eq["price"],
                text="EQL",
                xanchor="left",
                yanchor="top",
                showarrow=False,
                font=dict(size=9, color="#c4b5fd"),
            )

    if layers.get("sweep", True) and smc.get("sweeps"):
        sw_x = [max(0, s["idx"] - offset) for s in smc["sweeps"]]
        sw_y = [s["price"] for s in smc["sweeps"]]
        fig.add_trace(
            go.Scatter(
                x=sw_x,
                y=sw_y,
                mode="markers+text",
                text=["SWEEP" for _ in smc["sweeps"]],
                textposition="top center",
                textfont=dict(size=9, color="#facc15"),
                marker=dict(symbol="diamond", size=7, color="#facc15"),
                showlegend=False,
            )
        )

    if layers.get("bos", True):
        for br in smc.get("structure_breaks", []):
            bx = max(0, br["idx"] - offset)
            is_up = br["dir"] == "up"
            fig.add_shape(
                type="line",
                x0=max(0, bx - 6),
                x1=bx,
                y0=br["price"],
                y1=br["price"],
                line=dict(width=1, dash="solid", color="#34d399" if is_up else "#f87171"),
            )
            fig.add_annotation(
                x=bx,
                y=br["price"],
                text=br["label"],
                xanchor="right",
                yanchor="bottom" if is_up else "top",
                showarrow=False,
                font=dict(size=9, color="#6ee7b7" if is_up else "#fca5a5"),
            )

    if layers.get("levels", True) and signal_obj is not None:
        entry_v = parse_price(signal_obj.entry_price)
        sl_v = parse_price(signal_obj.stop_loss)
        tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, last_close)
        for label, val, col in [
            ("ENTRY", entry_v, "#38bdf8"),
            ("SL", sl_v, "#fb7185"),
            ("TP1", tp1_v, "#86efac"),
            ("TP2", tp2_v, "#4ade80"),
            ("TP3", tp3_v, "#16a34a"),
        ]:
            if val is not None:
                fig.add_hline(
                    y=val,
                    line_dash="dash",
                    line_width=1.2,
                    line_color=col,
                    annotation_text=f"{label} {val:.{dec}f}",
                    annotation_position="top left",
                )

    for line_item in custom_lines:
        p = line_item["price"]
        lbl = line_item.get("label") or f"{p:.{dec}f}"
        col = line_item.get("color", "#f59e0b")
        fig.add_hline(
            y=p,
            line_dash="solid",
            line_width=1.6,
            line_color=col,
            annotation_text=lbl,
            annotation_position="right",
        )

    fig.add_hline(y=last_close, line_dash="dot", line_width=1, line_color=price_color)
    fig.add_annotation(
        x=n - 1,
        y=last_close,
        xref="x",
        yref="y",
        text=f"{last_close:.{dec}f}",
        xanchor="left",
        xshift=6,
        showarrow=False,
        bgcolor=price_color,
        font=dict(color="#ffffff", size=11),
        borderpad=3,
    )

    y_axis_cfg = dict(
        side="right",
        automargin=True,
        tickformat=f".{dec}f",
        showgrid=True,
        gridcolor="rgba(255,255,255,0.06)",
        tickfont=dict(color="#e2e8f0", size=11),
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.28)",
        spikethickness=1,
        fixedrange=False,
    )

    if zoom_factor is not None:
        y_min = float(view_df["low"].min())
        y_max = float(view_df["high"].max())
        y_mid = (y_min + y_max) / 2
        y_half = max(((y_max - y_min) / 2) * zoom_factor, 1e-6)
        y_axis_cfg["range"] = [y_mid - y_half, y_mid + y_half]

    tick_step = max(1, n // 5)
    tick_vals = x_idx[::tick_step]
    tick_text = [x_labels[i] for i in tick_vals]

    fig.update_layout(
        uirevision=chart_key,
        xaxis_rangeslider_visible=False,
        dragmode="zoom",
        height=680,
        paper_bgcolor="#111318",
        plot_bgcolor="#111318",
        margin=dict(l=6, r=115, t=12, b=36),
        showlegend=False,
        hovermode="closest",
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_text,
        showgrid=True,
        gridcolor="rgba(255,255,255,0.06)",
        tickfont=dict(color="#94a3b8", size=11),
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.28)",
        spikethickness=1,
        fixedrange=False,
    )
    fig.update_yaxes(**y_axis_cfg)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def render_signal_banner(signal: TradeSignal, last_close: float):
    entry_v = parse_price(signal.entry_price)
    if entry_v is not None and last_close > 0:
        drift_pct = abs(entry_v - last_close) / last_close * 100.0
        if drift_pct > 1.5:
            st.error(
                f"⚠️ تنبیہ: AI کا Entry ({format_price(entry_v)}) موجودہ قیمت ({format_price(last_close)}) سے "
                f"{drift_pct:.2f}% دور ہے۔ نیچے **دوبارہ AI** بٹن دبائیں یا ڈیٹا فیڈ چیک کریں۔"
            )

    tp1, tp2, tp3 = compute_three_tps(signal, last_close)
    st.markdown(f"### فیصلہ: **{signal.decision}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entry Price", signal.entry_price)
    c2.metric("Stop Loss (SL)", signal.stop_loss)
    c3.metric(
        "TP1 / TP2",
        f"{format_price(tp1) if tp1 else signal.tp1} / {format_price(tp2) if tp2 else signal.tp2}",
    )
    c4.metric(
        "TP3 (Final) & R:R",
        f"{format_price(tp3) if tp3 else signal.take_profit} ({signal.risk_reward})",
    )

    with st.expander("SMC تفصیلات اور وجہ دیکھیں"):
        s1, s2, s3, s4 = st.columns(4)
        s1.info(f"**Structure:** {signal.market_structure}")
        s2.info(f"**Liquidity:** {signal.liquidity_zone}")
        s3.info(f"**FVG:** {signal.fvg_zone}")
        s4.info(f"**Order Block:** {signal.order_block}")
        st.write(f"**وجہ:** {signal.reason}")
        st.caption("نوٹ: یہ صرف خودکار تجزیہ ہے، مالی مشورہ نہیں۔")


@st.cache_data(ttl=45)
def cached_ai_analysis(cache_key: str, api_key: str, prompt_text: str) -> dict:
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=TradeSignal,
    )
    response = generate_with_fallback(client, contents=[prompt_text], config=config)
    signal = response.parsed
    if signal is None and response.text:
        signal = TradeSignal.model_validate_json(response.text)
    if signal is None:
        raise ValueError("سگنل پارس نہیں ہو سکا۔")
    return signal.model_dump()


def analyze_image_signal(client, contents):
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=TradeSignal,
    )
    try:
        response = generate_with_fallback(client, contents=contents, config=config)
    except Exception:
        st.error("سرور عارضی طور پر مصروف ہے، براہِ کرم 30 سیکنڈ بعد دوبارہ دبائیں۔")
        return None
    signal = response.parsed
    if signal is None and response.text:
        signal = TradeSignal.model_validate_json(response.text)
    if signal is None:
        st.error("سگنل پارس نہیں ہو سکا، براہِ کرم دوبارہ کوشش کریں۔")
        return None
    return signal


api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Streamlit Secrets میں GEMINI_API_KEY موجود نہیں ہے۔")
    st.stop()

client = genai.Client(api_key=api_key)
st.session_state.setdefault("custom_lines", [])
st.session_state.setdefault("focus_candles", 28)
st.session_state.setdefault("zoom_factor", 0.75)
st.session_state.setdefault("lock_zoom_range", True)

tab_live, tab_chart = st.tabs(["📡 MT5 زوم SMC چارٹ (3-TP)", "🖼️ چارٹ امیج اینالائزر"])

with tab_live:
    col_coin, col_tf, col_custom = st.columns([2, 1, 2])
    with col_coin:
        selected_label = st.selectbox("سمبل منتخب کریں", list(MARKET_ASSETS.keys()), index=0)
    with col_tf:
        timeframe = st.selectbox("ٹائم فریم", TIMEFRAMES, index=1)
    with col_custom:
        custom_symbol = st.text_input(
            "یا کوئی اور سمبل لکھیں (اختیاری)",
            placeholder="مثال: XAUUSD+, XAUUSDT, BTCUSDT",
        )

    if custom_symbol.strip():
        sym = custom_symbol.strip().upper()
        if sym.startswith("XAUUSD"):
            kind, code = "mt5_gold", "XAU/USD"
        elif sym.startswith("XAU") and sym.endswith("USDT"):
            kind, code = "futures", sym
        else:
            kind, code = "crypto", sym
        display_name = sym
    else:
        kind, code = MARKET_ASSETS[selected_label]
        display_name = selected_label

    c_auto, c_refresh, c_reai = st.columns([2, 1, 1])
    auto_refresh = c_auto.toggle("آٹو اپ ڈیٹ (15s)", value=False)
    manual_refresh = c_refresh.button("ریفریش")
    force_ai = c_reai.button("دوبارہ AI", type="primary")

    l1, l2, l3, l4, l5, l6 = st.columns(6)
    layers = {
        "fvg": l1.checkbox("FVG", value=True),
        "ob": l2.checkbox("Order Block", value=True),
        "liq": l3.checkbox("EQH/EQL", value=True),
        "sweep": l4.checkbox("Sweeps", value=True),
        "bos": l5.checkbox("BOS/CHoCH", value=True),
        "levels": l6.checkbox("TP1-3/SL", value=True),
    }

    try:
        df, source_name, is_fallback = fetch_market_data(kind, code, timeframe)
    except Exception as e:
        st.error(f"ڈیٹا لوڈ نہیں ہو سکا: {e}")
        st.stop()

    last_row = df.iloc[-1]
    last_close_val = float(last_row["close"])
    last_time_str = str(last_row["time"])
    dec = price_decimals(last_close_val)

    if is_fallback:
        st.warning(
            f"⚠️ **{source_name}** چل رہا ہے (آخری کینڈل: `{last_time_str}` | قیمت: `{last_close_val:.{dec}f}`)۔ "
            "MT5 کے `XAUUSD+` سے بالکل برابر قیمت کے لیے Streamlit Secrets میں درست `TWELVEDATA_API_KEY` لگائیں۔"
        )
    else:
        st.caption(
            f"🟢 **لائیو فیڈ:** {source_name}  |  آخری کینڈل: `{last_time_str}`  |  موجودہ قیمت: `{last_close_val:.{dec}f}`"
        )

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("↕ پھیلائیں"):
        st.session_state["zoom_factor"] = max(0.2, round(st.session_state["zoom_factor"] - 0.15, 2))
        st.session_state["lock_zoom_range"] = True
        st.rerun()
    if b2.button("↕ سکیڑیں"):
        st.session_state["zoom_factor"] = min(2.5, round(st.session_state["zoom_factor"] + 0.15, 2))
        st.session_state["lock_zoom_range"] = True
        st.rerun()
    if b3.button("↔ کینڈل بڑی"):
        st.session_state["focus_candles"] = max(10, st.session_state["focus_candles"] - 6)
        st.rerun()
    if b4.button("↔ کینڈل چھوٹی"):
        st.session_state["focus_candles"] = min(100, st.session_state["focus_candles"] + 6)
        st.rerun()
    if b5.button("↺ فری زوم"):
        st.session_state["lock_zoom_range"] = not st.session_state["lock_zoom_range"]
        st.rerun()

    z1, z2 = st.columns([2, 2])
    focus_candles = z1.slider(
        "کینڈل فوکس (تعداد)",
        min_value=10,
        max_value=100,
        value=st.session_state["focus_candles"],
        step=1,
    )
    zoom_factor = z2.slider(
        "سائیڈ اسکیل زوم (اپ/ڈاؤن)",
        min_value=0.2,
        max_value=2.5,
        value=st.session_state["zoom_factor"],
        step=0.05,
    )
    st.session_state["focus_candles"] = focus_candles
    st.session_state["zoom_factor"] = zoom_factor

    p1, p2, p3, p4 = st.columns([2, 2, 1, 1])
    line_price_input = p1.number_input(
        "ٹک / پرائس لائن قیمت",
        value=float(f"{last_close_val:.{dec}f}"),
        step=0.1 if dec >= 2 else 0.01,
        format=f"%.{dec}f",
    )
    line_label_input = p2.text_input("لیبل (اختیاری)", placeholder="مثال: Mark / Key")
    if p3.button("لائن لگائیں"):
        st.session_state["custom_lines"].append(
            {
                "price": float(line_price_input),
                "label": line_label_input.strip() or f"Mark {line_price_input:.{dec}f}",
                "color": "#f59e0b",
            }
        )
        st.rerun()
    if p4.button("لائن ہٹائیں"):
        if st.session_state["custom_lines"]:
            st.session_state["custom_lines"].pop()
            st.rerun()

    smc = detect_smc_engine(df)
    price_bucket = round(last_close_val, 1 if last_close_val >= 100 else 3)
    analysis_key = f"{kind}:{code}:{timeframe}:{last_time_str}:{price_bucket}"
    if force_ai:
        cached_ai_analysis.clear()
        st.cache_data.clear()
        analysis_key = f"{analysis_key}:{int(time.time())}"

    recent_df = df.tail(25)
    recent_low = float(recent_df["low"].min())
    recent_high = float(recent_df["high"].max())
    recent_rows = (
        recent_df[["time", "open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi_14"]]
        .assign(time=lambda x: x["time"].astype(str))
        .to_dict(orient="records")
    )

    prompt_text = (
        f"آپ ایک SMC ٹریڈنگ تجزیہ کار ہیں۔ {display_name} ({timeframe}, سورس: {source_name}) کا تجزیہ کریں۔\n"
        f"لازمی: موجودہ لائیو قیمت {last_close_val:.{dec}f} ہے اور حالیہ رینج {recent_low:.{dec}f} سے {recent_high:.{dec}f} ہے۔ "
        f"entry_price لازماً موجودہ قیمت {last_close_val:.{dec}f} کے قریب دیں، پرانے نیچے یا اوپر کے دور لیول ہرگز نہ دیں۔\n"
        f"Structure: {smc['structure']}, FVGs: {len(smc['fvgs'])}, "
        f"OBs: {len(smc['order_blocks'])}, Sweeps: {len(smc['sweeps'])}, "
        f"Breaks: {len(smc['structure_breaks'])}. "
        f"BUY، SELL یا WAIT، entry_price، stop_loss، tp1، tp2، tp3 (فائنل TP)، take_profit (tp3 کے برابر)، "
        f"risk_reward، market_structure، liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔\n"
        f"ڈیٹا: {recent_rows}"
    )

    signal_obj = None
    try:
        with st.spinner("لائیو قیمت اور SMC اسٹریٹجیز کا تجزیہ ہو رہا ہے..."):
            signal_dict = cached_ai_analysis(analysis_key, api_key, prompt_text)
            signal_obj = TradeSignal.model_validate(signal_dict)
    except Exception:
        st.warning("AI سگنل عارضی طور پر دستیاب نہیں ہے؛ SMC چارٹ نیچے موجود ہے۔")

    if signal_obj is not None:
        render_signal_banner(signal_obj, last_close_val)

    render_risk_manager(signal_obj, last_close_val, kind)

    chart_key = f"{kind}:{code}:{timeframe}:{focus_candles}:{zoom_factor if st.session_state['lock_zoom_range'] else 'free'}"
    render_mt5_touch_chart(
        df,
        smc,
        signal_obj,
        display_name,
        timeframe,
        layers,
        focus_candles,
        st.session_state["custom_lines"],
        zoom_factor if st.session_state["lock_zoom_range"] else None,
        chart_key,
    )

    if manual_refresh:
        st.cache_data.clear()
        st.rerun()

    if auto_refresh:
        time.sleep(15)
        st.rerun()

with tab_chart:
    uploaded_file = st.file_uploader(
        "چارٹ کی تصویر اپلوڈ کریں",
        type=["png", "jpg", "jpeg", "webp"],
    )
    if uploaded_file is not None:
        st.image(uploaded_file, caption="اپلوڈ شدہ چارٹ", use_container_width=True)
        if st.button("تصویر کا تجزیہ کریں"):
            image_bytes = uploaded_file.getvalue()
            mime_type = uploaded_file.type or "image/png"
            contents = [
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                (
                    "اس ٹریڈنگ چارٹ کا SMC تجزیہ کریں اور BUY، SELL یا WAIT، "
                    "entry_price، stop_loss، tp1، tp2، tp3، take_profit، risk_reward، "
                    "market_structure، liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔"
                ),
            ]
            with st.spinner("چارٹ کا تجزیہ ہو رہا ہے..."):
                signal = analyze_image_signal(client, contents)
            if signal:
                render_signal_banner(signal, 0.0)
                render_risk_manager(signal, 0.0, "mt5_gold")
