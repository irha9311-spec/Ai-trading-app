import re
import time
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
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
    .scan-card {
        background: rgba(10, 22, 22, 0.92);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .card-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    .card-label { font-size: 14px; font-weight: 700; color: #f0fdfa; }
    .card-sub { font-size: 12px; color: #94a3b8; }
    .card-val-green { font-size: 17px; font-weight: 800; color: #34d399; font-family: monospace; }
    .card-val-red { font-size: 17px; font-weight: 800; color: #f87171; font-family: monospace; }
    .card-val-cyan { font-size: 17px; font-weight: 800; color: #2dd4bf; font-family: monospace; }
    .sl-card {
        background: rgba(69, 10, 10, 0.6);
        border: 1px solid rgba(248, 113, 113, 0.5);
        border-radius: 16px;
        padding: 14px 16px;
        margin-top: 8px;
    }
    .hero-dir-up { font-size: 36px; font-weight: 900; color: #22c55e; line-height: 1.05; }
    .hero-dir-down { font-size: 36px; font-weight: 900; color: #ef4444; line-height: 1.05; }
    .hero-dir-wait { font-size: 36px; font-weight: 900; color: #facc15; line-height: 1.05; }
    .hero-conf { font-size: 32px; font-weight: 800; color: #f8fafc; line-height: 1.05; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
    confidence_pct: int = 75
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


MODELS = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"]

MARKET_ASSETS = {
    "XAUUSD+ (MT5 Gold)": ("mt5_gold", "XAU/USD"),
    "XAUUSDT (Gold Futures)": ("futures", "XAUUSDT"),
    "PAXG/USDT (Gold Token)": ("crypto", "PAXGUSDT"),
    "BTC/USDT (Bitcoin)": ("crypto", "BTCUSDT"),
    "ETH/USDT (Ethereum)": ("crypto", "ETHUSDT"),
    "SOL/USDT (Solana)": ("crypto", "SOLUSDT"),
    "EUR/USD (Euro / USD)": ("fx", "EURUSD"),
    "GBP/USD (British Pound / USD)": ("fx", "GBPUSD"),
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
    m = re.search(r"[-+]?\d*\.?\d+", value.replace(",", ""))
    return float(m.group(0)) if m else None


def price_decimals(price: float) -> int:
    p = abs(price)
    if p >= 500:
        return 2
    if p >= 10:
        return 3
    if p >= 1:
        return 4
    return 5


def format_price(price: float | None) -> str:
    return "N/A" if price is None else f"{price:.{price_decimals(price)}f}"


def get_pip_size(kind: str, code: str, price: float) -> float:
    up = f"{kind} {code}".upper()
    if any(k in up for k in ("MT5_GOLD", "FUTURES", "XAU", "PAXG")):
        return 0.1
    if "JPY" in up:
        return 0.01
    if kind == "fx":
        return 0.0001
    return 1.0 if price >= 100 else (0.01 if price >= 1 else 0.0001)


def price_to_pips(entry: float | None, target: float | None, pip_size: float) -> float:
    if entry is None or target is None or pip_size <= 0:
        return 0.0
    return abs(target - entry) / pip_size


def compute_three_tps(signal_obj: TradeSignal, last_close: float):
    entry = parse_price(signal_obj.entry_price) or last_close
    sl = parse_price(signal_obj.stop_loss)
    tp3 = parse_price(signal_obj.tp3) or parse_price(signal_obj.take_profit)
    if tp3 is None and sl is not None and entry != sl:
        direction = (
            1.0
            if signal_obj.decision == "BUY"
            else (-1.0 if signal_obj.decision == "SELL" else (1.0 if entry > sl else -1.0))
        )
        tp3 = entry + direction * abs(entry - sl) * 3.0
    if tp3 is None:
        return None, None, None
    move = tp3 - entry
    return entry + move / 3.0, entry + (2.0 * move) / 3.0, tp3


def align_signal_to_live_price(signal: TradeSignal, last_close: float, max_drift_pct: float = 0.5):
    if last_close <= 0:
        return signal, False
    entry_v = parse_price(signal.entry_price)
    if entry_v is None or abs(entry_v - last_close) / last_close * 100.0 <= max_drift_pct:
        return signal, False
    delta = last_close - entry_v
    sl_v = parse_price(signal.stop_loss)
    tp3_v = parse_price(signal.tp3) or parse_price(signal.take_profit)
    new_entry = last_close
    new_sl = (sl_v + delta) if sl_v is not None else last_close * (0.996 if signal.decision == "BUY" else 1.004)
    new_tp3 = (tp3_v + delta) if tp3_v is not None else last_close * (1.012 if signal.decision == "BUY" else 0.988)
    new_tp1 = new_entry + (new_tp3 - new_entry) / 3.0
    new_tp2 = new_entry + (2.0 * (new_tp3 - new_entry)) / 3.0
    return (
        signal.model_copy(
            update={
                "entry_price": format_price(new_entry),
                "stop_loss": format_price(new_sl),
                "tp1": format_price(new_tp1),
                "tp2": format_price(new_tp2),
                "tp3": format_price(new_tp3),
                "take_profit": format_price(new_tp3),
                "reason": f"{signal.reason} (لائیو قیمت {format_price(last_close)} کے مطابق Sync)",
            }
        ),
        True,
    )


def generate_with_fallback(client, contents, config=None):
    last_err = None
    for m in MODELS:
        for attempt in range(2):
            try:
                return client.models.generate_content(model=m, contents=contents, config=config)
            except errors.ServerError as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
            except errors.ClientError as e:
                if getattr(e, "code", None) == 404 or "404" in str(e):
                    last_err = e
                    break
                raise
    raise last_err or RuntimeError("تمام ماڈلز ناکام۔")


def enrich_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    df["rsi_14"] = (100 - (100 / (1 + rs))).fillna(50)
    return df


@st.cache_data(ttl=5)
def fetch_twelvedata(symbol: str, interval: str, api_key: str) -> pd.DataFrame:
    td_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": symbol, "interval": td_map.get(interval, "15min"), "outputsize": 120, "apikey": api_key},
        timeout=8,
    )
    r.raise_for_status()
    payload = r.json()
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(payload.get("message", "Twelve Data خالی ہے۔"))
    df = pd.DataFrame(values)
    df["time"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("time").reset_index(drop=True)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return enrich_df(df)


@st.cache_data(ttl=4)
def fetch_binance(symbol: str, interval: str, futures: bool = False) -> pd.DataFrame:
    urls = (
        ["https://fapi.binance.com/fapi/v1/klines"]
        if futures
        else ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]
    )
    last_err = None
    for url in urls:
        try:
            r = requests.get(url, params={"symbol": symbol.upper(), "interval": interval, "limit": 120}, timeout=6)
            r.raise_for_status()
            raw = r.json()
            df = pd.DataFrame(
                raw,
                columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "trades", "tbb", "tbq", "ignore"],
            )
            df["time"] = pd.to_datetime(df["open_time"], unit="ms")
            return enrich_df(df)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Binance ناکام: {last_err}")


@st.cache_data(ttl=30)
def fetch_coingecko_paxg_series() -> pd.DataFrame:
    r = requests.get(
        "https://api.coingecko.com/api/v3/coins/pax-gold/market_chart",
        params={"vs_currency": "usd", "days": "7"},
        timeout=8,
    )
    r.raise_for_status()
    prices = r.json().get("prices") or []
    if not prices:
        raise ValueError("CoinGecko PAXG خالی ہے۔")
    rows = []
    for i, (ts, p) in enumerate(prices[-90:]):
        val = float(p)
        prev = float(prices[-90:][i - 1][1]) if i > 0 else val
        rows.append(
            {
                "time": pd.to_datetime(ts, unit="ms"),
                "open": prev,
                "high": max(prev, val) * 1.0008,
                "low": min(prev, val) * 0.9992,
                "close": val,
                "volume": 0.0,
            }
        )
    return enrich_df(pd.DataFrame(rows))


@st.cache_data(ttl=60)
def fetch_fx_spot(code: str) -> pd.DataFrame:
    r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=8)
    r.raise_for_status()
    rates = r.json().get("rates") or {}
    if code == "EURUSD":
        rate = 1.0 / float(rates["EUR"])
    elif code == "GBPUSD":
        rate = 1.0 / float(rates["GBP"])
    else:
        rate = float(rates[code])
    now = pd.Timestamp.utcnow().tz_localize(None)
    rows = []
    for i in range(30):
        t = now - pd.Timedelta(minutes=(29 - i) * 15)
        rows.append({"time": t, "open": rate, "high": rate, "low": rate, "close": rate, "volume": 0.0})
    return enrich_df(pd.DataFrame(rows))


def fetch_market_data(kind: str, code: str, tf: str):
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if kind == "mt5_gold":
        if td_key:
            try:
                return fetch_twelvedata("XAU/USD", tf, td_key), "Twelve Data XAU/USD", False
            except Exception:
                pass
        try:
            return fetch_binance("PAXGUSDT", tf, False), "Binance PAXG/USDT", True
        except Exception:
            return fetch_coingecko_paxg_series(), "CoinGecko PAXG/USD", True
    if kind == "futures":
        try:
            return fetch_binance(code, tf, True), "Binance Futures", False
        except Exception:
            return fetch_coingecko_paxg_series(), "CoinGecko PAXG/USD", True
    if kind == "crypto":
        try:
            return fetch_binance(code, tf, False), "Binance Spot", False
        except Exception:
            if code == "PAXGUSDT":
                return fetch_coingecko_paxg_series(), "CoinGecko PAXG/USD", True
            raise
    if td_key and code in ("EURUSD", "GBPUSD"):
        try:
            return fetch_twelvedata(f"{code[:3]}/{code[3:]}", tf, td_key), f"Twelve Data {code}", False
        except Exception:
            pass
    return fetch_fx_spot(code), "Open ER-API Spot", True


def render_top_live_stream_ticker(label: str, src: str, price: float, prev_price: float, dec: int, stream_on: bool, ws_symbol: str | None):
    delta = price - prev_price
    color = "#34d399" if delta >= 0 else "#f87171"
    arrow = "▲" if delta >= 0 else "▼"
    ws_js = ""
    if stream_on and ws_symbol:
        ws_js = f"""
        <script>
        (function() {{
          const elPrice = document.getElementById("ws-price");
          const elStatus = document.getElementById("ws-status");
          const offset = {float(st.session_state.get("mt5_offset", 0.0))};
          const dec = {dec};
          try {{
            const ws = new WebSocket("wss://stream.binance.com:9443/ws/{ws_symbol.lower()}@miniTicker");
            ws.onopen = () => {{ if (elStatus) elStatus.textContent = "WS LIVE"; }};
            ws.onmessage = (ev) => {{
              const d = JSON.parse(ev.data);
              if (d && d.c && elPrice) {{
                const v = parseFloat(d.c) + offset;
                elPrice.textContent = v.toFixed(dec);
              }}
            }};
          }} catch (e) {{}}
        }})();
        </script>
        """
    html = f"""
    <div style="display:flex;justify-content:space-between;align-items:center;
                background:rgba(12,31,29,0.92);border:1px solid rgba(45,212,191,0.35);
                border-radius:16px;padding:12px 18px;margin-bottom:10px;font-family:monospace;">
      <div>
        <span style="background:rgba(16,185,129,0.18);color:#6ee7b7;border:1px solid rgba(52,211,153,0.5);
                     padding:2px 9px;border-radius:999px;font-size:11px;font-weight:800;" id="ws-status">
          {"LIVE" if stream_on else "PAUSED"}
        </span>
        <span style="color:#ecfdf5;font-weight:800;font-size:15px;margin-left:8px;">{label}</span>
        <span style="color:#94a3b8;font-size:12px;margin-left:8px;">{src}</span>
      </div>
      <div style="text-align:right;">
        <span id="ws-price" style="color:{color};font-size:24px;font-weight:900;">{price:.{dec}f}</span>
        <span style="color:{color};font-size:13px;margin-left:6px;">{arrow} {delta:+.{dec}f}</span>
      </div>
    </div>
    {ws_js}
    """
    components.html(html, height=74)


@st.cache_data(ttl=20)
def cached_ai_analysis(cache_key: str, api_key: str, prompt: str) -> dict:
    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
    resp = generate_with_fallback(client, contents=[prompt], config=cfg)
    sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
    if sig is None:
        raise ValueError("سگنل پارس نہیں ہو سکا۔")
    return sig.model_dump()


api_key = st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
st.session_state.setdefault("mt5_offset", 0.0)

tab_live, tab_upload = st.tabs(["📡 Live Stream Scan", "📷 Upload Chart"])

with tab_live:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    selected = c1.selectbox("Pair", list(MARKET_ASSETS.keys()), index=0)
    tf = c2.selectbox("TF", TIMEFRAMES, index=2)
    offset = c3.number_input("MT5 Offset", step=0.5, format="%.2f", key="mt5_offset")
    stream = c4.toggle("Stream (6s)", value=False)

    kind, code = MARKET_ASSETS[selected]
    try:
        df, src, is_fallback = fetch_market_data(kind, code, tf)
    except Exception as e:
        st.error(f"ڈیٹا نہیں مل سکا: {e}")
        st.stop()

    df = df.copy()
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] + float(offset)

    last_close = float(df.iloc[-1]["close"])
    prev_close = float(df.iloc[-2]["close"]) if len(df) > 1 else last_close
    last_time = str(df.iloc[-1]["time"])
    dec = price_decimals(last_close)

    ws_symbol = code if kind == "crypto" else None
    render_top_live_stream_ticker(selected, f"{src} · {last_time}", last_close, prev_close, dec, stream, ws_symbol)

    b1, b2 = st.columns([1, 4])
    if b1.button("Force Fresh Tick"):
        st.cache_data.clear()
        st.rerun()
    if is_fallback:
        b2.caption("⚠️ سرور پر براہِ راست بروکر/Binance نہ ملنے پر متبادل فیڈ چل رہی ہے؛ MT5 Offset سے برابر کر لیں۔")

    signal_obj = None
    was_adjusted = False
    if api_key:
        price_bucket = round(last_close, 1 if last_close >= 100 else 3)
        cache_key = f"{kind}:{code}:{src}:{tf}:{last_time}:{price_bucket}"
        rows = df.tail(20)[["time", "open", "high", "low", "close", "rsi_14"]].assign(time=lambda x: x["time"].astype(str)).to_dict(orient="records")
        prompt = (
            f"Analyze {selected} ({tf}, {src}). LIVE PRICE: {last_close:.{dec}f}. "
            f"entry_price MUST be within ±0.5% of {last_close:.{dec}f}. "
            f"Return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, "
            f"risk_reward, market_structure, liquidity_zone, fvg_zone, order_block, and short Urdu reason. Data: {rows}"
        )
        try:
            sig = TradeSignal.model_validate(cached_ai_analysis(cache_key, api_key, prompt))
            signal_obj, was_adjusted = align_signal_to_live_price(sig, last_close, max_drift_pct=0.5)
        except Exception as e:
            st.warning(f"AI فی الحال دستیاب نہیں ({e})؛ چارٹ چل رہا ہے۔")

    col_chart, col_cards = st.columns([1.25, 1])
    with col_chart:
        view_df = df.tail(45).reset_index(drop=True)
        n = len(view_df)
        x_idx = list(range(n))
        x_labels = view_df["time"].dt.strftime("%H:%M").tolist()
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=x_idx, open=view_df["open"], high=view_df["high"], low=view_df["low"], close=view_df["close"],
                    increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                    increasing_fillcolor="#22c55e", decreasing_fillcolor="#ef4444", whiskerwidth=0.25, showlegend=False,
                )
            ]
        )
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
        p_col = "#22c55e" if last_close >= float(view_df.iloc[-1]["open"]) else "#ef4444"
        fig.add_hline(y=last_close, line_dash="dot", line_width=1.2, line_color="#2dd4bf")
        fig.add_annotation(x=n - 1, y=last_close, xref="x", yref="y", text=f"{last_close:.{dec}f}",
                           xanchor="left", xshift=6, showarrow=False, bgcolor=p_col, font=dict(color="#fff", size=11), borderpad=3)
        tick_step = max(1, n // 4)
        fig.update_layout(
            uirevision=f"{kind}:{code}:{tf}", xaxis_rangeslider_visible=False, dragmode="zoom", height=400,
            paper_bgcolor="#071212", plot_bgcolor="#071212", margin=dict(l=4, r=85, t=10, b=28), showlegend=False,
        )
        fig.update_xaxes(tickmode="array", tickvals=x_idx[::tick_step], ticktext=[x_labels[i] for i in x_idx[::tick_step]],
                         gridcolor="rgba(45,212,191,0.08)", tickfont=dict(color="#94a3b8", size=10), fixedrange=False)
        fig.update_yaxes(side="right", tickformat=f".{dec}f", gridcolor="rgba(45,212,191,0.08)",
                         tickfont=dict(color="#e2e8f0", size=10), fixedrange=False)
        plotly_chart_compat(fig, config={"displayModeBar": False, "scrollZoom": True})

    with col_cards:
        if signal_obj is not None:
            entry_v = parse_price(signal_obj.entry_price) or last_close
            sl_v = parse_price(signal_obj.stop_loss)
            tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, last_close)
            pip_size = get_pip_size(kind, code, last_close)
            dir_cls = "hero-dir-up" if signal_obj.decision == "BUY" else ("hero-dir-down" if signal_obj.decision == "SELL" else "hero-dir-wait")
            dir_txt = "UP ▲" if signal_obj.decision == "BUY" else ("DOWN ▼" if signal_obj.decision == "SELL" else "WAIT ◆")
            st.markdown(
                f"""
                <div class="scan-card"><div class="card-row">
                    <div class="{dir_cls}">{dir_txt}</div>
                    <div class="hero-conf">{max(1, min(99, int(signal_obj.confidence_pct)))}%<div class="card-sub" style="text-align:right;">Confidence</div></div>
                </div></div>
                <div class="scan-card"><div class="card-row">
                    <div><div class="card-label">Entry Point</div><div class="card-sub">Live synced</div></div>
                    <div class="card-val-cyan">{format_price(entry_v)}</div>
                </div></div>
                <div class="scan-card">
                    <div class="card-row"><div><div class="card-label">TP1 (1/3)</div><div class="card-sub">{price_to_pips(entry_v, tp1_v, pip_size):.1f} pips</div></div><div class="card-val-green">{format_price(tp1_v)}</div></div>
                    <hr style="border-color:rgba(255,255,255,0.07);margin:8px 0;">
                    <div class="card-row"><div><div class="card-label">TP2 (2/3)</div><div class="card-sub">{price_to_pips(entry_v, tp2_v, pip_size):.1f} pips</div></div><div class="card-val-green">{format_price(tp2_v)}</div></div>
                    <hr style="border-color:rgba(255,255,255,0.07);margin:8px 0;">
                    <div class="card-row"><div><div class="card-label">TP3 Final (3/3)</div><div class="card-sub">{price_to_pips(entry_v, tp3_v, pip_size):.1f} pips · {signal_obj.risk_reward}</div></div><div class="card-val-green">{format_price(tp3_v)}</div></div>
                </div>
                <div class="sl-card"><div class="card-row">
                    <div><div class="card-label">SL (1 Stop Loss)</div><div class="card-sub">{price_to_pips(entry_v, sl_v, pip_size):.1f} pips</div></div>
                    <div class="card-val-red">{format_price(sl_v)}</div>
                </div></div>
                """,
                unsafe_allow_html=True,
            )
            if was_adjusted:
                st.caption("🔄 رینج لائیو قیمت کے مطابق Sync کر دی گئی ہے۔")
        else:
            st.info("چارٹ چل رہا ہے؛ AI سگنل کے لیے درست `GEMINI_API_KEY` چیک کریں۔")

    if stream:
        time.sleep(6)
        st.rerun()

with tab_upload:
    mode = st.radio("سورس", ["Gallery", "Camera"], horizontal=True)
    uploaded = st.camera_input("تصویر لیں") if mode == "Camera" else st.file_uploader("چارٹ اپلوڈ کریں", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is not None:
        image_compat(uploaded, caption="MT5 Chart")
        if st.button("Scan Chart", type="primary") and client:
            cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
            resp = generate_with_fallback(
                client,
                contents=[
                    types.Part.from_bytes(data=uploaded.getvalue(), mime_type=uploaded.type or "image/png"),
                    "Analyze this MT5 chart with SMC and return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, risk_reward, market_structure, liquidity_zone, fvg_zone, order_block, and short Urdu reason.",
                ],
                config=cfg,
            )
            sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
            if sig:
                st.json(sig.model_dump())
