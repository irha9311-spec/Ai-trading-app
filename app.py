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
    "Live-Price Locked SMC Analyzer + 1 SL / 3 برابر TPs و Pips + MT5 زوم چارٹ"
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
    signal: TradeSignal, last_close: float, max_drift_pct: float = 1.5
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

    new_entry = last_close
    new_sl = (sl_v + delta) if sl_v is not None else (
        last_close * (0.995 if signal.decision == "BUY" else 1.005)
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
            "reason": f"{signal.reason} (لائیو قیمت {format_price(last_close)} کے مطابق Auto-Aligned)",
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
                    {"x0": shs[i]["idx"], "x1": n - 1, "price": (shs[i]["price"] + shs[j]["price"]) / 2}
                )
                break

    sls = engine["swing_lows"]
    for i in range(len(sls)):
        for j in range(i + 1, len(sls)):
            if abs(sls[i]["price"] - sls[j]["price"]) <= eq_tol:
                engine["eq_lows"].append(
                    {"x0": sls[i]["idx"], "x1": n - 1, "price": (sls[i]["price"] + sls[j]["price"]) / 2}
                )
                break

    for i in range(2, n):
        prev2_h = float(recent.loc[i - 2, "high"])
        prev2_l = float(recent.loc[i - 2, "low"])
        curr_l = float(recent.loc[i, "low"])
        curr_h = float(recent.loc[i, "high"])
        if curr_l > prev2_h:
            engine["fvgs"].append({"type": "Bullish FVG", "x0": i - 1, "x1": n - 1, "bottom": prev2_h, "top": curr_l})
        elif curr_h < prev2_l:
            engine["fvgs"].append({"type": "Bearish FVG", "x0": i - 1, "x1": n - 1, "bottom": curr_h, "top": prev2_l})

    bodies = (recent["close"] - recent["open"]).abs()
    avg_body = float(bodies.tail(25).mean()) or 1e-9
    for i in range(1, n - 1):
        prev_o, prev_c = float(recent.loc[i, "open"]), float(recent.loc[i, "close"])
        next_o, next_c = float(recent.loc[i + 1, "open"]), float(recent.loc[i + 1, "close"])
        impulse = abs(next_c - next_o)
        if next_c > next_o and impulse > avg_body * 1.55 and prev_c < prev_o:
            engine["order_blocks"].append(
                {"type": "Bullish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])}
            )
        elif next_c < next_o and impulse > avg_body * 1.55 and prev_c > prev_o:
            engine["order_blocks"].append(
                {"type": "Bearish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])}
            )

    for i in range(3, n):
        c_h, c_l, c_c = float(recent.loc[i, "high"]), float(recent.loc[i, "low"]), float(recent.loc[i, "close"])
        prev_highs = [s["price"] for s in shs if s["idx"] < i]
        prev_lows = [s["price"] for s in sls if s["idx"] < i]
        if prev_highs:
            ref_h = max(prev_highs[-2:])
            if c_h > ref_h and c_c < ref_h:
                engine["sweeps"].append({"type": "BUY-SIDE SWEEP", "idx": i, "price": c_h, "dir": "down"})
        if prev_lows:
            ref_l = min(prev_lows[-2:])
            if c_l < ref_l and c_c > ref_l:
                engine["sweeps"].append({"type": "SELL-SIDE SWEEP", "idx": i, "price": c_l, "dir": "up"})

    trend = "range"
    last_sh = shs[-2]["price"] if len(shs) >= 2 else None
    last_sl = sls[-2]["price"] if len(sls) >= 2 else None
    for i in range(4, n):
        c_close, prev_close = float(recent.loc[i, "close"]), float(recent.loc[i - 1, "close"])
        if last_sh is not None and prev_close <= last_sh < c_close:
            tag = "CHoCH" if trend == "bear" else "BOS"
            engine["structure_breaks"].append({"label": f"Bull {tag}", "idx": i, "price": last_sh, "dir": "up"})
            trend = "bull"
        elif last_sl is not None and prev_close >= last_sl > c_close:
            tag = "CHoCH" if trend == "bull" else "BOS"
            engine["structure_breaks"].append({"label": f"Bear {tag}", "idx": i, "price": last_sl, "dir": "down"})
            trend = "bear"

    if trend == "bull":
        engine["structure"] = "Bullish (BOS / CHoCH)"
    elif trend == "bear":
        engine["structure"] = "Bearish (BOS / CHoCH)"

    for key in ["swing_highs", "swing_lows", "fvgs", "order_blocks", "sweeps", "structure_breaks"]:
        engine[key] = engine[key][-4:]
    engine["eq_highs"] = engine["eq_highs"][-2:]
    engine["eq_lows"] = engine["eq_lows"][-2:]
    return engine


def _parse_klines_df(raw: list) -> pd.DataFrame:
    if not isinstance(raw, list) or not raw:
        raise ValueError("خالی ڈیٹا موصول ہوا۔")
    df = pd.DataFrame(
        raw,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    return enrich_indicators(df)


@st.cache_data(ttl=15)
def fetch_twelvedata_klines(symbol: str, interval: str, api_key: str, outputsize: int = 120) -> pd.DataFrame:
    td_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
    resp = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": symbol, "interval": td_map.get(interval, "5min"), "outputsize": outputsize, "apikey": api_key},
        timeout=12,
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


@st.cache_data(ttl=10)
def fetch_binance_futures_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    resp = requests.get(
        "https://fapi.binance.com/fapi/v1/klines",
        params={"symbol": symbol.strip().upper(), "interval": interval, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    return _parse_klines_df(resp.json())


@st.cache_data(ttl=10)
def fetch_binance_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    symbol = symbol.strip().upper()
    last_err = None
    for url in ["https://api.binance.com/api/v3/klines", "https://data-api.binance.vision/api/v3/klines"]:
        try:
            resp = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
            resp.raise_for_status()
            return _parse_klines_df(resp.json())
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Binance ڈیٹا نہیں مل سکا: {last_err}")


@st.cache_data(ttl=300)
def fetch_stooq_history(code: str) -> pd.DataFrame:
    resp = requests.get(f"https://stooq.com/q/d/l/?s={code.lower()}&i=d", timeout=12)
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


@st.cache_data(ttl=300)
def fetch_usd_fx_rate(currency_code: str) -> pd.DataFrame:
    resp = requests.get("https://open.er-api.com/v6/latest/USD", timeout=12)
    resp.raise_for_status()
    rates = resp.json().get("rates", {})
    code = currency_code.upper()
    if code not in rates:
        raise ValueError(f"{code} ریٹ دستیاب نہیں ہے۔")
    rate = float(rates[code])
    now = pd.Timestamp.utcnow().tz_localize(None)
    return enrich_indicators(pd.DataFrame([{"time": now, "open": rate, "high": rate, "low": rate, "close": rate, "volume": 0.0}]))


def fetch_market_data(kind: str, code: str, timeframe: str) -> tuple[pd.DataFrame, str, bool]:
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if kind == "mt5_gold":
        if td_key:
            try:
                return fetch_twelvedata_klines("XAU/USD", timeframe, td_key, 120), "Twelve Data XAU/USD (Live)", False
            except Exception:
                pass
        try:
            return fetch_binance_klines("PAXGUSDT", timeframe, limit=120), "Binance PAXG/USDT (Proxy Fallback)", True
        except Exception:
            return fetch_stooq_history("XAUUSD"), "Stooq XAU/USD Daily (Fallback)", True
    if kind == "futures":
        try:
            return fetch_binance_futures_klines(code, timeframe, limit=120), "Binance Futures (Live)", False
        except Exception:
            if code == "XAUUSDT":
                return fetch_binance_klines("PAXGUSDT", timeframe, limit=120), "Binance PAXG Spot (Fallback)", True
            raise
    if kind == "crypto":
        return fetch_binance_klines(code, timeframe, limit=120), "Binance Spot (Live)", False
    if kind == "metal_fx":
        if td_key and code in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"):
            pair = f"{code[:3]}/{code[3:]}"
            try:
                return fetch_twelvedata_klines(pair, timeframe, td_key, 120), f"Twelve Data {pair} (Live)", False
            except Exception:
                pass
        return fetch_stooq_history(code), "Stooq Daily (Fallback)", True
    if kind == "fx_rate":
        return fetch_usd_fx_rate(code), "Open ER-API (USD Spot)", False
    raise ValueError("نامعلوم مارکیٹ قسم۔")


def render_risk_manager(signal_obj, last_close: float, kind: str, code: str):
    st.markdown("### رسک مینجمنٹ (1 SL + 3 برابر TPs اور Pips)")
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
    pip_size = get_pip_size(kind, code, entry_val or last_close)

    tp1, tp2, tp3 = compute_three_tps(signal_obj, last_close) if signal_obj else (None, None, None)

    sl_dist = abs(entry_val - sl_val) if (entry_val is not None and sl_val is not None) else 0.0
    sl_pips = price_to_pips(entry_val, sl_val, pip_size)
    tp1_pips = price_to_pips(entry_val, tp1, pip_size)
    tp2_pips = price_to_pips(entry_val, tp2, pip_size)
    tp3_pips = price_to_pips(entry_val, tp3, pip_size)

    est_lots = (risk_amount / (sl_dist * contract_size)) if sl_dist > 0 else 0.0

    weight = 1.0 / 3.0
    tp_profits = []
    for idx, tp_v in enumerate([tp1, tp2, tp3]):
        if tp_v is not None and sl_dist > 0 and entry_val is not None:
            rr_i = abs(tp_v - entry_val) / sl_dist
            tp_profits.append(risk_amount * weight * rr_i)
        else:
            rr_i = target_rr * ((idx + 1) / 3.0)
            tp_profits.append(risk_amount * weight * rr_i)

    total_profit = sum(tp_profits)
    total_reward_pct = (total_profit / balance) * 100.0 if balance > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("کنفرم SL (رسک)", f"-${risk_amount:.2f}", f"{sl_pips:.1f} pips | -{risk_pct:.2f}%")
    k2.metric("کل منافع (TP1+TP2+TP3)", f"+${total_profit:.2f}", f"+{total_reward_pct:.2f}%")
    k3.metric("فائنل TP3 پپس", f"{tp3_pips:.1f} pips" if tp3 is not None else "N/A")
    k4.metric("اندازاً Lot / Units", f"{est_lots:.2f}" if est_lots > 0 else "N/A")

    t1, t2, t3 = st.columns(3)
    t1.success(f"**TP1 (33%):** {format_price(tp1)} | **{tp1_pips:.1f} pips** | +${tp_profits[0]:.2f}")
    t2.info(f"**TP2 (33%):** {format_price(tp2)} | **{tp2_pips:.1f} pips** | +${tp_profits[1]:.2f}")
    t3.warning(f"**TP3 (34%):** {format_price(tp3)} | **{tp3_pips:.1f} pips** | +${tp_profits[2]:.2f}")


def render_mt5_touch_chart(
    df: pd.DataFrame, smc: dict, signal_obj, display_name: str, timeframe: str,
    layers: dict, focus_candles: int, custom_lines: list[dict],
    zoom_factor: float | None, chart_key: str, kind: str, code: str,
):
    if df is None or len(df) <= 1:
        st.warning("کینڈل چارٹ کے لیے کم از کم 2 کینڈلز درکار ہیں (اس جوڑے کے لیے صرف اسپاٹ ریٹ ہے)۔")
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
                x=x_idx, open=view_df["open"], high=view_df["high"], low=view_df["low"], close=view_df["close"],
                text=x_labels, increasing_line_color="#22b573", decreasing_line_color="#e5484d",
                increasing_fillcolor="#22b573", decreasing_fillcolor="#e5484d", whiskerwidth=0.25, showlegend=False,
            )
        ]
    )

    if layers.get("fvg", True):
        for fvg in smc.get("fvgs", []):
            x0, x1 = max(0, fvg["x0"] - offset), min(n - 1, fvg["x1"] - offset)
            if x1 > x0:
                is_bull = "Bullish" in fvg["type"]
                fig.add_shape(
                    type="rect", x0=x0, x1=x1, y0=fvg["bottom"], y1=fvg["top"],
                    fillcolor="rgba(34,181,115,0.16)" if is_bull else "rgba(229,72,77,0.16)",
                    line=dict(width=0),
                )

    if layers.get("ob", True):
        for ob in smc.get("order_blocks", []):
            x0, x1 = max(0, ob["x0"] - offset), min(n - 1, ob["x1"] - offset)
            if x1 > x0:
                is_bull = "Bullish" in ob["type"]
                fig.add_shape(
                    type="rect", x0=x0, x1=x1, y0=ob["bottom"], y1=ob["top"],
                    fillcolor="rgba(56,189,248,0.11)" if is_bull else "rgba(251,146,60,0.12)",
                    line=dict(width=1, dash="dot", color="#38bdf8" if is_bull else "#fb923c"),
                )

    if layers.get("liq", True):
        for eq in smc.get("eq_highs", []):
            fig.add_shape(
                type="line", x0=max(0, eq["x0"] - offset), x1=n - 1, y0=eq["price"], y1=eq["price"],
                line=dict(width=1, dash="dash", color="rgba(250,204,21,0.65)"),
            )
        for eq in smc.get("eq_lows", []):
            fig.add_shape(
                type="line", x0=max(0, eq["x0"] - offset), x1=n - 1, y0=eq["price"], y1=eq["price"],
                line=dict(width=1, dash="dash", color="rgba(167,139,250,0.65)"),
            )

    if layers.get("sweep", True) and smc.get("sweeps"):
        fig.add_trace(
            go.Scatter(
                x=[max(0, s["idx"] - offset) for s in smc["sweeps"]],
                y=[s["price"] for s in smc["sweeps"]],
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
                type="line", x0=max(0, bx - 6), x1=bx, y0=br["price"], y1=br["price"],
                line=dict(width=1, dash="solid", color="#34d399" if is_up else "#f87171"),
            )

    if layers.get("levels", True) and signal_obj is not None:
        entry_v = parse_price(signal_obj.entry_price)
        sl_v = parse_price(signal_obj.stop_loss)
        tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, last_close)
        pip_size = get_pip_size(kind, code, last_close)
        for label, val, col in [
            ("ENTRY", entry_v, "#38bdf8"),
            (f"SL ({price_to_pips(entry_v, sl_v, pip_size):.1f}p)", sl_v, "#fb7185"),
            (f"TP1 ({price_to_pips(entry_v, tp1_v, pip_size):.1f}p)", tp1_v, "#86efac"),
            (f"TP2 ({price_to_pips(entry_v, tp2_v, pip_size):.1f}p)", tp2_v, "#4ade80"),
            (f"TP3 ({price_to_pips(entry_v, tp3_v, pip_size):.1f}p)", tp3_v, "#16a34a"),
        ]:
            if val is not None:
                fig.add_hline(
                    y=val, line_dash="dash", line_width=1.2, line_color=col,
                    annotation_text=f"{label} {val:.{dec}f}", annotation_position="top left",
                )

    for line_item in custom_lines:
        p = line_item["price"]
        fig.add_hline(
            y=p, line_dash="solid", line_width=1.6, line_color=line_item.get("color", "#f59e0b"),
            annotation_text=line_item.get("label") or f"{p:.{dec}f}", annotation_position="right",
        )

    fig.add_hline(y=last_close, line_dash="dot", line_width=1, line_color=price_color)
    fig.add_annotation(
        x=n - 1, y=last_close, xref="x", yref="y", text=f"{last_close:.{dec}f}",
        xanchor="left", xshift=6, showarrow=False, bgcolor=price_color,
        font=dict(color="#fff", size=11), borderpad=3,
    )

    y_axis_cfg = dict(
        side="right", automargin=True, tickformat=f".{dec}f", showgrid=True,
        gridcolor="rgba(255,255,255,0.06)", tickfont=dict(color="#e2e8f0", size=11),
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.28)", spikethickness=1, fixedrange=False,
    )
    if zoom_factor is not None:
        y_mid = (float(view_df["low"].min()) + float(view_df["high"].max())) / 2
        y_half = max(((float(view_df["high"].max()) - float(view_df["low"].min())) / 2) * zoom_factor, 1e-6)
        y_axis_cfg["range"] = [y_mid - y_half, y_mid + y_half]

    tick_step = max(1, n // 5)
    tick_vals = x_idx[::tick_step]
    fig.update_layout(
        uirevision=chart_key, xaxis_rangeslider_visible=False, dragmode="zoom", height=680,
        paper_bgcolor="#111318", plot_bgcolor="#111318", margin=dict(l=6, r=115, t=12, b=36),
        showlegend=False, hovermode="closest",
    )
    fig.update_xaxes(
        tickmode="array", tickvals=tick_vals, ticktext=[x_labels[i] for i in tick_vals],
        showgrid=True, gridcolor="rgba(255,255,255,0.06)", tickfont=dict(color="#94a3b8", size=11),
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.28)", spikethickness=1, fixedrange=False,
    )
    fig.update_yaxes(**y_axis_cfg)
    plotly_chart_compat(
        fig,
        config={"displayModeBar": True, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


def render_signal_banner(signal: TradeSignal, last_close: float, was_adjusted: bool):
    entry_v = parse_price(signal.entry_price)
    drift_txt = ""
    if entry_v is not None and last_close > 0:
        drift_pct = (entry_v - last_close) / last_close * 100.0
        drift_txt = f" (Δ {drift_pct:+.2f}%)"

    if was_adjusted:
        st.info(
            f"🔄 AI کا پرانا Entry مارکیٹ سے بہت دور تھا، اس لیے موجودہ قیمت **{format_price(last_close)}** کے مطابق Auto-Align کر دیا گیا ہے۔"
        )

    tp1, tp2, tp3 = compute_three_tps(signal, last_close)
    st.markdown(f"### فیصلہ: **{signal.decision}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entry Price", f"{signal.entry_price}{drift_txt}")
    c2.metric("Stop Loss (SL)", signal.stop_loss)
    c3.metric("TP1 / TP2", f"{format_price(tp1)} / {format_price(tp2)}")
    c4.metric("TP3 (Final) & R:R", f"{format_price(tp3)} ({signal.risk_reward})")

    with st.expander("SMC تفصیلات اور وجہ دیکھیں"):
        s1, s2, s3, s4 = st.columns(4)
        s1.info(f"**Structure:** {signal.market_structure}")
        s2.info(f"**Liquidity:** {signal.liquidity_zone}")
        s3.info(f"**FVG:** {signal.fvg_zone}")
        s4.info(f"**Order Block:** {signal.order_block}")
        st.write(f"**وجہ:** {signal.reason}")


@st.cache_data(ttl=45)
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
    try:
        response = generate_with_fallback(client, contents=contents, config=config)
    except Exception as e:
        st.error(f"AI تجزیہ ناکام رہا: {e}")
        return None
    signal = response.parsed
    if signal is None and response.text:
        signal = TradeSignal.model_validate_json(response.text)
    return signal


api_key = st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
if not api_key:
    st.warning("Streamlit Secrets میں GEMINI_API_KEY نہیں ملی؛ چارٹ اور SMC زونز پھر بھی چل رہے ہیں۔")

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
        timeframe = st.selectbox("ٹائم فریم", TIMEFRAMES, index=2)
    with col_custom:
        custom_symbol = st.text_input("یا کوئی اور سمبل لکھیں (اختیاری)", placeholder="مثال: XAUUSD+, XAUUSDT, BTCUSDT")

    if custom_symbol.strip():
        sym = custom_symbol.strip().upper()
        kind, code = (
            ("mt5_gold", "XAU/USD")
            if sym.startswith("XAUUSD")
            else (("futures", sym) if sym.startswith("XAU") and sym.endswith("USDT") else ("crypto", sym))
        )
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
            "MT5 کے برابر فیڈ کے لیے Secrets میں `TWELVEDATA_API_KEY` شامل کریں۔"
        )
    else:
        st.caption(f"🟢 **لائیو فیڈ:** {source_name} | آخری کینڈل: `{last_time_str}` | قیمت: `{last_close_val:.{dec}f}`")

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
    focus_candles = z1.slider("کینڈل فوکس (تعداد)", 10, 100, st.session_state["focus_candles"], 1)
    zoom_factor = z2.slider("سائیڈ اسکیل زوم (اپ/ڈاؤن)", 0.2, 2.5, st.session_state["zoom_factor"], 0.05)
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
            {"price": float(line_price_input), "label": line_label_input.strip() or f"Mark {line_price_input:.{dec}f}", "color": "#f59e0b"}
        )
        st.rerun()
    if p4.button("لائن ہٹائیں") and st.session_state["custom_lines"]:
        st.session_state["custom_lines"].pop()
        st.rerun()

    smc = detect_smc_engine(df)
    signal_obj = None
    was_adjusted = False
    if api_key:
        price_bucket = round(last_close_val, 1 if last_close_val >= 100 else 3)
        analysis_key = f"{kind}:{code}:{source_name}:{timeframe}:{last_time_str}:{price_bucket}"
        if force_ai:
            cached_ai_analysis.clear()
            st.cache_data.clear()
            analysis_key = f"{analysis_key}:{int(time.time())}"

        recent_df = df.tail(25)
        recent_rows = (
            recent_df[["time", "open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi_14"]]
            .assign(time=lambda x: x["time"].astype(str))
            .to_dict(orient="records")
        )
        prompt_text = (
            f"آپ ایک SMC ٹریڈنگ تجزیہ کار ہیں۔ {display_name} ({timeframe}, سورس: {source_name}) کا تجزیہ کریں۔\n"
            f"سخت شرط: موجودہ لائیو قیمت {last_close_val:.{dec}f} ہے، حالیہ رینج {recent_df['low'].min():.{dec}f} سے {recent_df['high'].max():.{dec}f}۔ "
            f"entry_price لازماً {last_close_val:.{dec}f} کے ±1.5% کے اندر ہونا چاہیے۔ پرانے ڈپ یا دور کے لیول ہرگز نہ دیں۔\n"
            f"BUY، SELL یا WAIT، entry_price، stop_loss، tp1، tp2، tp3 (فائنل TP)، take_profit، risk_reward، "
            f"market_structure، liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔\nڈیٹا: {recent_rows}"
        )
        try:
            signal_dict = cached_ai_analysis(analysis_key, api_key, prompt_text)
            raw_signal = TradeSignal.model_validate(signal_dict)
            signal_obj, was_adjusted = align_signal_to_live_price(raw_signal, last_close_val)
            if was_adjusted:
                cached_ai_analysis.clear()
                retry_key = f"{analysis_key}:live_lock:{int(time.time() // 10)}"
                retry_prompt = prompt_text + f"\nتنبیہ: پچھلا Entry مارکیٹ سے باہر تھا، اب صرف {last_close_val:.{dec}f} کے قریب لیول دیں۔"
                retry_dict = cached_ai_analysis(retry_key, api_key, retry_prompt)
                signal_obj, was_adjusted = align_signal_to_live_price(
                    TradeSignal.model_validate(retry_dict), last_close_val
                )
        except Exception as e:
            st.warning(f"AI سگنل فی الحال نہیں آیا ({e})؛ چارٹ نیچے موجود ہے۔")

    if signal_obj is not None:
        render_signal_banner(signal_obj, last_close_val, was_adjusted)

    render_risk_manager(signal_obj, last_close_val, kind, code)

    chart_key = f"{kind}:{code}:{timeframe}:{focus_candles}:{zoom_factor if st.session_state['lock_zoom_range'] else 'free'}"
    render_mt5_touch_chart(
        df, smc, signal_obj, display_name, timeframe, layers,
        focus_candles, st.session_state["custom_lines"],
        zoom_factor if st.session_state["lock_zoom_range"] else None,
        chart_key, kind, code,
    )

    if manual_refresh:
        st.cache_data.clear()
        st.rerun()
    if auto_refresh:
        time.sleep(15)
        st.rerun()

with tab_chart:
    uploaded_file = st.file_uploader("چارٹ کی تصویر اپلوڈ کریں", type=["png", "jpg", "jpeg", "webp"])
    if uploaded_file is not None:
        image_compat(uploaded_file, caption="اپلوڈ شدہ چارٹ")
        if st.button("تصویر کا تجزیہ کریں") and client:
            contents = [
                types.Part.from_bytes(data=uploaded_file.getvalue(), mime_type=uploaded_file.type or "image/png"),
                "اس ٹریڈنگ چارٹ کا SMC تجزیہ کریں اور BUY، SELL یا WAIT، entry_price، stop_loss، tp1، tp2، tp3، take_profit، risk_reward، market_structure، liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔",
            ]
            signal = analyze_image_signal(client, contents)
            if signal:
                render_signal_banner(signal, 0.0, False)
                render_risk_manager(signal, 0.0, "mt5_gold", "XAU/USD")
