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
st.caption("کینڈل چارٹ + لائیو کرپٹو / XAUUSD+ / گولڈ / ڈالر + چارٹ امیج تجزیہ")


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

st.session_state.setdefault("live_df", None)
st.session_state.setdefault("live_source", "")
st.session_state.setdefault("live_key", "")
st.session_state.setdefault("last_signal", None)

tab_live, tab_chart = st.tabs(["📡 لائیو کینڈل چارٹ و تجزیہ", "🖼️ چارٹ امیج اینالائزر"])

with tab_live:
    col_coin, col_tf, col_custom = st.columns([2, 1, 2])
    with col_coin:
        selected_label = st.selectbox(
            "سمبل منتخب کریں",
            list(MARKET_ASSETS.keys()),
            index=0,
        )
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

    current_key = f"{kind}:{code}:{timeframe}"

    c_toggle, c_btn = st.columns([2, 1])
    auto_refresh = c_toggle.toggle("چارٹ آٹو اپ ڈیٹ (ہر 30 سیکنڈ)", value=False)
    manual_refresh = c_btn.button("چارٹ ریفریش کریں")

    if (
        st.session_state["live_df"] is None
        or st.session_state["live_key"] != current_key
        or manual_refresh
        or auto_refresh
    ):
        try:
            df, source_name = fetch_market_data(kind, code, timeframe)
            st.session_state["live_df"] = df
            st.session_state["live_source"] = source_name
            st.session_state["live_key"] = current_key
        except Exception as e:
            st.error(f"ڈیٹا لوڈ نہیں ہو سکا: {e}")

    df = st.session_state["live_df"]
    if df is not None and not df.empty:
        st.caption(f"ڈیٹا سورس: {st.session_state['live_source']}")
        last_row = df.iloc[-1]
        prev_row = df.iloc[-2] if len(df) > 1 else last_row
        change_pct = (
            ((last_row["close"] - prev_row["close"]) / prev_row["close"]) * 100
            if prev_row["close"] != 0
            else 0.0
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{display_name} قیمت", f"{last_row['close']:.6g}", f"{change_pct:+.2f}%")
        m2.metric("RSI (14)", f"{last_row['rsi_14']:.2f}")
        m3.metric("EMA 20", f"{last_row['ema_20']:.6g}")
        m4.metric("EMA 50", f"{last_row['ema_50']:.6g}")

        if len(df) > 1:
            fig = go.Figure(
                data=[
                    go.Candlestick(
                        x=df["time"],
                        open=df["open"],
                        high=df["high"],
                        low=df["low"],
                        close=df["close"],
                        name="Price",
                    )
                ]
            )
            fig.add_trace(go.Scatter(x=df["time"], y=df["ema_20"], mode="lines", name="EMA 20"))
            fig.add_trace(go.Scatter(x=df["time"], y=df["ema_50"], mode="lines", name="EMA 50"))
            fig.update_layout(
                title=f"{display_name} ({timeframe})",
                xaxis_rangeslider_visible=False,
                height=460,
                template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("اس جوڑے کے لیے صرف اسپاٹ ریٹ دستیاب ہے، کینڈل چارٹ نہیں۔")

        if st.button("اس چارٹ کا AI تجزیہ کریں", type="primary"):
            recent_rows = (
                df[
                    [
                        "time",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "ema_20",
                        "ema_50",
                        "rsi_14",
                    ]
                ]
                .tail(25)
                .assign(time=lambda x: x["time"].astype(str))
                .to_dict(orient="records")
            )
            prompt = (
                f"{display_name} ({timeframe}, سورس: {st.session_state['live_source']}) کا تجزیہ کریں۔ "
                f"BUY، SELL یا WAIT، entry_price، stop_loss، take_profit، risk_reward اور مختصر reason (اردو) دیں۔\n"
                f"ڈیٹا: {recent_rows}"
            )
            with st.spinner("چارٹ کا AI تجزیہ ہو رہا ہے..."):
                signal = analyze_signal(client, [prompt])
            if signal:
                st.session_state["last_signal"] = signal

    if st.session_state["last_signal"] is not None:
        render_signal(st.session_state["last_signal"])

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
                    "اس ٹریڈنگ چارٹ کا تجزیہ کریں اور BUY، SELL یا WAIT میں سے "
                    "فیصلہ، entry_price، stop_loss، take_profit، risk_reward اور "
                    "مختصر reason (اردو میں) دیں۔"
                ),
            ]
            with st.spinner("چارٹ کا تجزیہ ہو رہا ہے..."):
                signal = analyze_signal(client, contents)
            if signal:
                render_signal(signal)
