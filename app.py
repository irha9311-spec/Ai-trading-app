import time
from typing import Literal

import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

st.set_page_config(page_title="AI Trading Signal Analyzer", layout="wide")
st.title("AI Trading Signal Analyzer")
st.caption("چارٹ امیج تجزیہ + لائیو آن لائن کرپٹو تجزیہ")


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
    entry_price: str
    stop_loss: str
    take_profit: str
    risk_reward: str
    reason: str


MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]

POPULAR_COINS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "AVAXUSDT",
]

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]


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
            raw = resp.json()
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
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)

            df["time"] = pd.to_datetime(df["open_time"], unit="ms")
            df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
            df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
            df["rsi_14"] = compute_rsi(df["close"], 14)
            return df
        except Exception as e:
            last_err = e

    raise RuntimeError(f"مارکیٹ ڈیٹا نہیں مل سکا: {last_err}")


def render_signal(signal: TradeSignal):
    st.subheader(f"فیصلہ: {signal.decision}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entry Price", signal.entry_price)
    c2.metric("Stop Loss", signal.stop_loss)
    c3.metric("Take Profit", signal.take_profit)
    c4.metric("Risk / Reward", signal.risk_reward)
    st.write(f"**وجہ:** {signal.reason}")
    st.caption("نوٹ: یہ صرف تجزیہ ہے، مالی مشورہ نہیں۔")


def analyze_signal(client, contents):
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=TradeSignal,
    )
    try:
        response = generate_with_fallback(client, contents=contents, config=config)
    except Exception:
        st.error(
            "سرور عارضی طور پر مصروف ہے، براہِ کرم 30 سیکنڈ بعد دوبارہ دبائیں۔"
        )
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

tab_live, tab_chart = st.tabs(["📡 لائیو آن لائن اینالائزر", "🖼️ چارٹ امیج اینالائزر"])

with tab_live:
    col_coin, col_tf, col_custom = st.columns([2, 1, 2])
    with col_coin:
        selected_coin = st.selectbox("کوائن منتخب کریں", POPULAR_COINS, index=2)
    with col_tf:
        timeframe = st.selectbox("ٹائم فریم", TIMEFRAMES, index=2)
    with col_custom:
        custom_symbol = st.text_input(
            "یا کوئی اور سمبل لکھیں (اختیاری)",
            placeholder="مثال: SUIUSDT, PEPEUSDT",
        )

    symbol = custom_symbol.strip().upper() if custom_symbol.strip() else selected_coin

    col_btn1, col_btn2 = st.columns([1, 1])
    load_live = col_btn1.button("لائیو ڈیٹا اور چارٹ دکھائیں")
    run_live_ai = col_btn2.button("لائیو AI تجزیہ کریں", type="primary")

    if load_live or run_live_ai:
        try:
            df = fetch_binance_klines(symbol, timeframe, limit=120)
        except Exception as e:
            st.error(str(e))
            st.stop()

        last_row = df.iloc[-1]
        prev_row = df.iloc[-2]
        change_pct = ((last_row["close"] - prev_row["close"]) / prev_row["close"]) * 100

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{symbol} قیمت", f"{last_row['close']:.6g}", f"{change_pct:+.2f}%")
        m2.metric("RSI (14)", f"{last_row['rsi_14']:.2f}")
        m3.metric("EMA 20", f"{last_row['ema_20']:.6g}")
        m4.metric("EMA 50", f"{last_row['ema_50']:.6g}")

        chart_df = df.set_index("time")[["close", "ema_20", "ema_50"]]
        st.line_chart(chart_df, use_container_width=True)

        with st.expander("تازہ ترین کینڈل ڈیٹا دیکھیں"):
            st.dataframe(
                df[["time", "open", "high", "low", "close", "volume", "rsi_14"]].tail(15),
                use_container_width=True,
            )

        if run_live_ai:
            recent_candles = df[
                ["time", "open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi_14"]
            ].tail(25).to_dict(orient="records")

            prompt = (
                f"آپ ایک ٹریڈنگ تجزیہ کار ہیں۔ {symbol} ({timeframe}) کے لائیو مارکیٹ ڈیٹا "
                f"اور انڈیکیٹرز کا تجزیہ کریں۔ BUY، SELL یا WAIT میں سے فیصلہ، entry_price، "
                f"stop_loss، take_profit، risk_reward اور مختصر reason (اردو میں) دیں۔\n"
                f"ڈیٹا: {recent_candles}"
            )
            with st.spinner("لائیو ڈیٹا کا AI تجزیہ ہو رہا ہے..."):
                signal = analyze_signal(client, [prompt])
            if signal:
                render_signal(signal)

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
                    "اس ٹریڈنگ چارٹ کا تجزیہ کریں اور BUY، SELL یا WAIT میں سے "
                    "فیصلہ، entry_price، stop_loss، take_profit، risk_reward اور "
                    "مختصر reason (اردو میں) دیں۔"
                ),
            ]
            with st.spinner("چارٹ کا تجزیہ ہو رہا ہے..."):
                signal = analyze_signal(client, contents)
            if signal:
                render_signal(signal)
