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
from plotly.subplots import make_subplots
from pydantic import BaseModel

st.set_page_config(page_title="AI Trading Signal Analyzer", layout="wide")
st.title("AI Trading Signal Analyzer")
st.caption(
    "TradingView اسٹائل SMC چارٹ (FVG, Order Blocks, Liquidity, Volume) + آٹو تجزیہ + امیج اینالائزر"
)


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
    entry_price: str
    stop_loss: str
    take_profit: str
    risk_reward: str
    market_structure: str
    liquidity_zone: str
    fvg_zone: str
    order_block: str
    reason: str


MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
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
                time.sleep(2 * (attempt + 1))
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


def detect_smc_zones(df: pd.DataFrame) -> dict:
    zones = {
        "swing_high": None,
        "swing_low": None,
        "fvgs": [],
        "order_blocks": [],
        "structure": "Range / Sideways",
    }
    if len(df) < 10:
        return zones

    recent = df.tail(80).reset_index(drop=True)
    zones["swing_high"] = float(recent["high"].max())
    zones["swing_low"] = float(recent["low"].min())

    highs = recent["high"]
    lows = recent["low"]
    if len(recent) > 25:
        if highs.iloc[-1] > highs.iloc[-25:-1].max() and lows.iloc[-1] > lows.iloc[-25:-1].min():
            zones["structure"] = "Bullish (HH / HL)"
        elif highs.iloc[-1] < highs.iloc[-25:-1].max() and lows.iloc[-1] < lows.iloc[-25:-1].min():
            zones["structure"] = "Bearish (LH / LL)"
        else:
            zones["structure"] = "Consolidation / Liquidity Build"

    # Fair Value Gaps (3-candle imbalance)
    for i in range(2, len(recent)):
        prev2 = recent.iloc[i - 2]
        curr = recent.iloc[i]
        if curr["low"] > prev2["high"]:
            zones["fvgs"].append(
                {
                    "type": "Bullish FVG",
                    "top": float(curr["low"]),
                    "bottom": float(prev2["high"]),
                    "time": curr["time"],
                }
            )
        elif curr["high"] < prev2["low"]:
            zones["fvgs"].append(
                {
                    "type": "Bearish FVG",
                    "top": float(prev2["low"]),
                    "bottom": float(curr["high"]),
                    "time": curr["time"],
                }
            )

    # Order Blocks
    avg_body = (recent["close"] - recent["open"]).abs().tail(20).mean() or 1e-9
    for i in range(1, len(recent) - 1):
        prev_c = recent.iloc[i]
        next_c = recent.iloc[i + 1]
        body = abs(next_c["close"] - next_c["open"])
        if next_c["close"] > next_c["open"] and body > avg_body * 1.5 and prev_c["close"] < prev_c["open"]:
            zones["order_blocks"].append(
                {
                    "type": "Bullish OB",
                    "top": float(prev_c["high"]),
                    "bottom": float(prev_c["low"]),
                    "time": prev_c["time"],
                }
            )
        elif next_c["close"] < next_c["open"] and body > avg_body * 1.5 and prev_c["close"] > prev_c["open"]:
            zones["order_blocks"].append(
                {
                    "type": "Bearish OB",
                    "top": float(prev_c["high"]),
                    "bottom": float(prev_c["low"]),
                    "time": prev_c["time"],
                }
            )

    zones["fvgs"] = zones["fvgs"][-4:]
    zones["order_blocks"] = zones["order_blocks"][-4:]
    return zones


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


@st.cache_data(ttl=60)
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


@st.cache_data(ttl=20)
def fetch_binance_futures_klines(
    symbol: str, interval: str, limit: int = 120
) -> pd.DataFrame:
    symbol = symbol.strip().upper()
    url = "https://fapi.binance.com/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return _parse_klines_df(resp.json())


@st.cache_data(ttl=20)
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


def fetch_market_data(kind: str, code: str, timeframe: str) -> tuple[pd.DataFrame, str]:
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if kind == "mt5_gold":
        if td_key:
            try:
                return (
                    fetch_twelvedata_klines("XAU/USD", timeframe, td_key, 120),
                    "Twelve Data XAU/USD (MT5 Gold Proxy)",
                )
            except Exception:
                pass
        try:
            return fetch_stooq_history("XAUUSD"), "Stooq XAU/USD Daily (Fallback)"
        except Exception:
            return (
                fetch_binance_klines("PAXGUSDT", timeframe, limit=120),
                "Binance PAXG Spot (Fallback)",
            )
    if kind == "futures":
        try:
            return (
                fetch_binance_futures_klines(code, timeframe, limit=120),
                "Binance Futures Klines",
            )
        except Exception:
            if code == "XAUUSDT":
                try:
                    return (
                        fetch_binance_klines("PAXGUSDT", timeframe, limit=120),
                        "Binance PAXG Spot (XAUUSDT Fallback)",
                    )
                except Exception:
                    return fetch_stooq_history("XAUUSD"), "Stooq XAU/USD (Fallback)"
            raise
    if kind == "crypto":
        return fetch_binance_klines(code, timeframe, limit=120), "Binance Live Klines"
    if kind == "metal_fx":
        try:
            return fetch_stooq_history(code), "Stooq Daily Market Data"
        except Exception:
            if code == "XAUUSD":
                return (
                    fetch_binance_klines("PAXGUSDT", timeframe, limit=120),
                    "Binance PAXG (Gold Proxy)",
                )
            raise
    if kind == "fx_rate":
        return fetch_usd_fx_rate(code), "Open ER-API (USD Spot)"
    raise ValueError("نامعلوم مارکیٹ قسم۔")


def render_tv_style_chart(df: pd.DataFrame, smc: dict, signal_obj, title: str):
    if len(df) <= 1:
        st.info("اس جوڑے کے لیے صرف اسپاٹ ریٹ دستیاب ہے، کینڈل چارٹ نہیں۔")
        return

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            increasing_fillcolor="#26a69a",
            decreasing_fillcolor="#ef5350",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["ema_20"],
            mode="lines",
            name="EMA 20",
            line=dict(width=1.4, color="#f5b041"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["ema_50"],
            mode="lines",
            name="EMA 50",
            line=dict(width=1.4, color="#5dade2"),
        ),
        row=1,
        col=1,
    )

    last_t = df["time"].iloc[-1]

    # FVG باکسز (صاف، بغیر بڑے متن کے)
    for fvg in smc.get("fvgs", []):
        is_bull = "Bullish" in fvg["type"]
        fig.add_shape(
            type="rect",
            x0=fvg["time"],
            x1=last_t,
            y0=fvg["bottom"],
            y1=fvg["top"],
            fillcolor="rgba(38, 166, 154, 0.20)" if is_bull else "rgba(239, 83, 80, 0.20)",
            line=dict(width=0),
            row=1,
            col=1,
        )

    # Order Block باکسز
    for ob in smc.get("order_blocks", []):
        is_bull = "Bullish" in ob["type"]
        fig.add_shape(
            type="rect",
            x0=ob["time"],
            x1=last_t,
            y0=ob["bottom"],
            y1=ob["top"],
            fillcolor="rgba(0, 212, 255, 0.10)" if is_bull else "rgba(255, 112, 67, 0.12)",
            line=dict(
                width=1,
                dash="dot",
                color="#26a69a" if is_bull else "#ef5350",
            ),
            row=1,
            col=1,
        )

    # Liquidity (Swing High / Low)
    if smc.get("swing_high") is not None:
        fig.add_hline(
            y=smc["swing_high"],
            line_dash="dash",
            line_width=1,
            line_color="rgba(255,255,255,0.35)",
            annotation_text="LIQ High",
            annotation_position="top left",
            row=1,
            col=1,
        )
    if smc.get("swing_low") is not None:
        fig.add_hline(
            y=smc["swing_low"],
            line_dash="dash",
            line_width=1,
            line_color="rgba(255,255,255,0.35)",
            annotation_text="LIQ Low",
            annotation_position="bottom left",
            row=1,
            col=1,
        )

    # Entry / SL / TP لکیریں
    if signal_obj is not None:
        for label, val, col in [
            ("ENTRY", parse_price(signal_obj.entry_price), "#00e5ff"),
            ("SL", parse_price(signal_obj.stop_loss), "#ff1744"),
            ("TP", parse_price(signal_obj.take_profit), "#00e676"),
        ]:
            if val is not None:
                fig.add_hline(
                    y=val,
                    line_dash="solid",
                    line_width=1.5,
                    line_color=col,
                    annotation_text=f"{label} {val}",
                    annotation_position="right",
                    row=1,
                    col=1,
                )

    # Volume بارز
    vol_colors = [
        "rgba(38, 166, 154, 0.7)" if c >= o else "rgba(239, 83, 80, 0.7)"
        for o, c in zip(df["open"], df["close"])
    ]
    fig.add_trace(
        go.Bar(x=df["time"], y=df["volume"], name="Volume", marker_color=vol_colors),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        height=620,
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        hovermode="x unified",
        margin=dict(l=10, r=60, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#1f2937")
    fig.update_yaxes(showgrid=True, gridcolor="#1f2937", side="right")
    st.plotly_chart(fig, use_container_width=True)


def render_signal_banner(signal: TradeSignal):
    st.markdown(f"### فیصلہ: **{signal.decision}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entry Price", signal.entry_price)
    c2.metric("Stop Loss (SL)", signal.stop_loss)
    c3.metric("Take Profit (TP)", signal.take_profit)
    c4.metric("Risk / Reward", signal.risk_reward)

    with st.expander("SMC تفصیلات اور وجہ دیکھیں"):
        s1, s2, s3, s4 = st.columns(4)
        s1.info(f"**Structure:** {signal.market_structure}")
        s2.info(f"**Liquidity:** {signal.liquidity_zone}")
        s3.info(f"**FVG:** {signal.fvg_zone}")
        s4.info(f"**Order Block:** {signal.order_block}")
        st.write(f"**وجہ:** {signal.reason}")
        st.caption("نوٹ: یہ صرف خودکار تجزیہ ہے، مالی مشورہ نہیں۔")


@st.cache_data(ttl=300)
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

tab_live, tab_chart = st.tabs(["📡 TradingView اسٹائل SMC چارٹ", "🖼️ چارٹ امیج اینالائزر"])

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
    auto_refresh = c_auto.toggle("چارٹ آٹو اپ ڈیٹ (ہر 30 سیکنڈ)", value=False)
    manual_refresh = c_refresh.button("چارٹ ریفریش")
    force_ai = c_reai.button("دوبارہ AI تجزیہ", type="primary")

    try:
        df, source_name = fetch_market_data(kind, code, timeframe)
    except Exception as e:
        st.error(f"ڈیٹا لوڈ نہیں ہو سکا: {e}")
        st.stop()

    smc = detect_smc_zones(df)
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) > 1 else last_row
    change_pct = (
        ((last_row["close"] - prev_row["close"]) / prev_row["close"]) * 100
        if prev_row["close"] != 0
        else 0.0
    )

    candle_bucket = str(last_row["time"])
    analysis_key = f"{kind}:{code}:{timeframe}:{candle_bucket}"
    if force_ai:
        cached_ai_analysis.clear()
        analysis_key = f"{analysis_key}:{int(time.time() // 5)}"

    recent_rows = (
        df[["time", "open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi_14"]]
        .tail(25)
        .assign(time=lambda x: x["time"].astype(str))
        .to_dict(orient="records")
    )

    prompt_text = (
        f"آپ ایک SMC ٹریڈنگ تجزیہ کار ہیں۔ {display_name} ({timeframe}, سورس: {source_name}) "
        f"کا تجزیہ کریں۔ Structure: {smc['structure']}, Swing High: {smc['swing_high']}, "
        f"Swing Low: {smc['swing_low']}, FVGs: {len(smc['fvgs'])}, OBs: {len(smc['order_blocks'])}. "
        f"BUY، SELL یا WAIT، entry_price، stop_loss، take_profit، risk_reward، "
        f"market_structure، liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔\n"
        f"ڈیٹا: {recent_rows}"
    )

    signal_obj = None
    try:
        with st.spinner("چارٹ اور SMC زونز کا خودکار تجزیہ ہو رہا ہے..."):
            signal_dict = cached_ai_analysis(analysis_key, api_key, prompt_text)
            signal_obj = TradeSignal.model_validate(signal_dict)
    except Exception:
        st.warning("AI سگنل عارضی طور پر دستیاب نہیں ہے؛ چارٹ اور SMC زونز نیچے موجود ہیں۔")

    if signal_obj is not None:
        render_signal_banner(signal_obj)

    st.caption(f"ڈیٹا سورس: {source_name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{display_name} قیمت", f"{last_row['close']:.6g}", f"{change_pct:+.2f}%")
    m2.metric("RSI (14)", f"{last_row['rsi_14']:.2f}")
    m3.metric("EMA 20", f"{last_row['ema_20']:.6g}")
    m4.metric("EMA 50", f"{last_row['ema_50']:.6g}")

    render_tv_style_chart(
        df,
        smc,
        signal_obj,
        f"{display_name} ({timeframe}) — {smc['structure']}",
    )

    if manual_refresh:
        st.rerun()

    if auto_refresh:
        time.sleep(30)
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
                    "entry_price، stop_loss، take_profit، risk_reward، market_structure، "
                    "liquidity_zone، fvg_zone، order_block اور مختصر reason (اردو) دیں۔"
                ),
            ]
            with st.spinner("چارٹ کا تجزیہ ہو رہا ہے..."):
                signal = analyze_image_signal(client, contents)
            if signal:
                render_signal_banner(signal)
