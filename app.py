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

st.set_page_config(page_title="XAUUSD Live AI Analyzer", layout="wide")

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
    .card {
        background: rgba(10, 22, 22, 0.92);
        border: 1px solid rgba(45, 212, 191, 0.24);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .sl-card {
        background: rgba(69, 10, 10, 0.62);
        border: 1px solid rgba(248, 113, 113, 0.55);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .tp-card {
        background: rgba(6, 52, 36, 0.55);
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .flex-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
    .muted { font-size: 12px; color: #94a3b8; }
    .title-sm { font-size: 14px; font-weight: 800; color: #f0fdfa; }
    .mono-cyan { font-size: 18px; font-weight: 900; color: #2dd4bf; font-family: monospace; }
    .mono-red { font-size: 18px; font-weight: 900; color: #f87171; font-family: monospace; }
    .mono-green { font-size: 18px; font-weight: 900; color: #34d399; font-family: monospace; }
    .sig-buy { font-size: 28px; font-weight: 900; color: #22c55e; }
    .sig-sell { font-size: 28px; font-weight: 900; color: #ef4444; }
    .sig-wait { font-size: 28px; font-weight: 900; color: #facc15; }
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
    risk_pct_recommended: float = 1.0
    market_structure: str
    fvg_zone: str
    order_block: str
    liquidity_zone: str
    candle_reading: str
    reason: str


MODELS = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"]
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


def fmt_gold(price: float | None) -> str:
    return "N/A" if price is None else f"{price:.2f}"


def price_to_pips(entry: float | None, target: float | None) -> float:
    if entry is None or target is None:
        return 0.0
    return abs(target - entry) / 0.1


def compute_three_tps(signal_obj: TradeSignal, live_price: float):
    entry = parse_price(signal_obj.entry_price) or live_price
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


def sync_signal_to_live_price(signal: TradeSignal, live_price: float, max_drift_pct: float = 0.5):
    if live_price <= 0:
        return signal, False
    entry_v = parse_price(signal.entry_price)
    if entry_v is None or abs(entry_v - live_price) / live_price * 100.0 <= max_drift_pct:
        return signal, False

    delta = live_price - entry_v
    sl_v = parse_price(signal.stop_loss)
    tp3_v = parse_price(signal.tp3) or parse_price(signal.take_profit)

    new_entry = live_price
    new_sl = (sl_v + delta) if sl_v is not None else (
        live_price * (0.996 if signal.decision == "BUY" else 1.004)
    )
    new_tp3 = (tp3_v + delta) if tp3_v is not None else (
        live_price * (1.012 if signal.decision == "BUY" else 0.988)
    )
    new_tp1 = new_entry + (new_tp3 - new_entry) / 3.0
    new_tp2 = new_entry + (2.0 * (new_tp3 - new_entry)) / 3.0

    return (
        signal.model_copy(
            update={
                "entry_price": fmt_gold(new_entry),
                "stop_loss": fmt_gold(new_sl),
                "tp1": fmt_gold(new_tp1),
                "tp2": fmt_gold(new_tp2),
                "tp3": fmt_gold(new_tp3),
                "take_profit": fmt_gold(new_tp3),
                "reason": f"{signal.reason} (لائیو XAUUSD ریٹ {fmt_gold(live_price)} کے مطابق Sync)",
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


def detect_smc_engine(df: pd.DataFrame) -> dict:
    out = {
        "structure": "Range / Sideways",
        "fvgs": [],
        "order_blocks": [],
        "candle_summary": "Neutral candles",
    }
    if len(df) < 8:
        return out
    recent = df.tail(80).reset_index(drop=True)
    n = len(recent)
    for i in range(2, n):
        p2h, p2l = float(recent.loc[i - 2, "high"]), float(recent.loc[i - 2, "low"])
        ch, cl = float(recent.loc[i, "high"]), float(recent.loc[i, "low"])
        if cl > p2h:
            out["fvgs"].append({"type": "Bullish FVG", "x0": i - 1, "x1": n - 1, "bottom": p2h, "top": cl})
        elif ch < p2l:
            out["fvgs"].append({"type": "Bearish FVG", "x0": i - 1, "x1": n - 1, "bottom": ch, "top": p2l})

    bodies = (recent["close"] - recent["open"]).abs()
    avg_body = float(bodies.tail(20).mean()) or 1e-9
    for i in range(1, n - 1):
        po, pc = float(recent.loc[i, "open"]), float(recent.loc[i, "close"])
        no, nc = float(recent.loc[i + 1, "open"]), float(recent.loc[i + 1, "close"])
        imp = abs(nc - no)
        if nc > no and imp > avg_body * 1.5 and pc < po:
            out["order_blocks"].append({"type": "Bullish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])})
        elif nc < no and imp > avg_body * 1.5 and pc > po:
            out["order_blocks"].append({"type": "Bearish OB", "x0": i, "x1": n - 1, "bottom": float(recent.loc[i, "low"]), "top": float(recent.loc[i, "high"])})

    last_c = recent.iloc[-1]
    body_last = abs(float(last_c["close"]) - float(last_c["open"]))
    upper_wick = float(last_c["high"]) - max(float(last_c["open"]), float(last_c["close"]))
    lower_wick = min(float(last_c["open"]), float(last_c["close"])) - float(last_c["low"])
    if lower_wick > body_last * 1.8:
        out["candle_summary"] = "Bullish Rejection Wick"
    elif upper_wick > body_last * 1.8:
        out["candle_summary"] = "Bearish Rejection Wick"
    else:
        out["candle_summary"] = "Bullish Momentum" if float(last_c["close"]) >= float(last_c["open"]) else "Bearish Momentum"

    if float(recent.iloc[-1]["close"]) > float(recent.iloc[-15]["high"]):
        out["structure"] = "Bullish BOS"
    elif float(recent.iloc[-1]["close"]) < float(recent.iloc[-15]["low"]):
        out["structure"] = "Bearish BOS"

    out["fvgs"] = out["fvgs"][-3:]
    out["order_blocks"] = out["order_blocks"][-3:]
    return out


@st.cache_data(ttl=5)
def fetch_twelvedata_gold(interval: str, api_key: str) -> pd.DataFrame:
    td_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": "XAU/USD", "interval": td_map.get(interval, "15min"), "outputsize": 120, "apikey": api_key},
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


@st.cache_data(ttl=5)
def fetch_binance_paxg(interval: str) -> pd.DataFrame:
    last_err = None
    for url in ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]:
        try:
            r = requests.get(url, params={"symbol": "PAXGUSDT", "interval": interval, "limit": 120}, timeout=6)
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
    raise RuntimeError(f"PAXG ناکام: {last_err}")


@st.cache_data(ttl=30)
def fetch_coingecko_paxg() -> pd.DataFrame:
    r = requests.get(
        "https://api.coingecko.com/api/v3/coins/pax-gold/market_chart",
        params={"vs_currency": "usd", "days": "7"},
        timeout=8,
    )
    r.raise_for_status()
    prices = r.json().get("prices") or []
    if not prices:
        raise ValueError("CoinGecko خالی ہے۔")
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


def fetch_xauusd_live(tf: str):
    td_key = st.secrets.get("TWELVEDATA_API_KEY")
    if td_key:
        try:
            return fetch_twelvedata_gold(tf, td_key), "Twelve Data XAU/USD (Live)", False
        except Exception:
            pass
    try:
        return fetch_binance_paxg(tf), "Binance PAXG/USDT (Gold Proxy)", True
    except Exception:
        return fetch_coingecko_paxg(), "CoinGecko PAXG/USD (Fallback)", True


def render_top_live_ticker(src: str, ts_str: str, price: float, prev_price: float, live_ws: bool, offset: float):
    delta = price - prev_price
    color = "#34d399" if delta >= 0 else "#f87171"
    arrow = "▲" if delta >= 0 else "▼"
    ws_js = ""
    if live_ws:
        ws_js = f"""
        <script>
        (function() {{
          const elPrice = document.getElementById("xau-live-val");
          const elTag = document.getElementById("xau-live-tag");
          try {{
            const ws = new WebSocket("wss://stream.binance.com:9443/ws/paxgusdt@miniTicker");
            ws.onopen = () => {{ if (elTag) elTag.textContent = "LIVE WS"; }};
            ws.onmessage = (ev) => {{
              const d = JSON.parse(ev.data);
              if (d && d.c && elPrice) {{
                elPrice.textContent = (parseFloat(d.c) + {offset}).toFixed(2);
              }}
            }};
          }} catch (e) {{}}
        }})();
        </script>
        """
    html = f"""
    <div style="display:flex;justify-content:space-between;align-items:center;
                background:rgba(12,31,29,0.95);border:1px solid rgba(45,212,191,0.45);
                border-radius:16px;padding:14px 20px;margin-bottom:12px;font-family:monospace;">
      <div>
        <span id="xau-live-tag" style="background:rgba(16,185,129,0.2);color:#6ee7b7;
              border:1px solid rgba(52,211,153,0.6);padding:3px 10px;border-radius:999px;
              font-size:12px;font-weight:900;">LIVE</span>
        <span style="color:#ecfdf5;font-weight:900;font-size:16px;margin-left:10px;">XAUUSD (GOLD)</span>
        <span style="color:#94a3b8;font-size:12px;margin-left:8px;">{src} · {ts_str}</span>
      </div>
      <div style="text-align:right;">
        <span id="xau-live-val" style="color:{color};font-size:28px;font-weight:900;">{price:.2f}</span>
        <span style="color:{color};font-size:14px;margin-left:6px;">{arrow} {delta:+.2f}</span>
      </div>
    </div>
    {ws_js}
    """
    components.html(html, height=82)


@st.cache_data(ttl=15)
def cached_ai_analysis(cache_key: str, api_key: str, prompt: str) -> dict:
    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
    resp = generate_with_fallback(client, contents=[prompt], config=cfg)
    sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
    if sig is None:
        raise ValueError("سگنل پارس نہیں ہو سکا۔")
    return sig.model_dump()


def render_signal_and_risk(signal_obj: TradeSignal, live_price: float, balance: float, risk_pct_input: float, lot_size: float, synced: bool):
    entry_v = parse_price(signal_obj.entry_price) or live_price
    sl_v = parse_price(signal_obj.stop_loss)
    tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, live_price)

    sl_pips = price_to_pips(entry_v, sl_v)
    tp1_pips = price_to_pips(entry_v, tp1_v)
    tp2_pips = price_to_pips(entry_v, tp2_v)
    tp3_pips = price_to_pips(entry_v, tp3_v)

    sl_dist = abs(entry_v - sl_v) if sl_v is not None else 0.0
    risk_usd = balance * (risk_pct_input / 100.0)
    contract_units = 100.0 * lot_size
    est_loss = sl_dist * contract_units if sl_dist > 0 else risk_usd

    tp_profits = []
    for tp_v in [tp1_v, tp2_v, tp3_v]:
        if tp_v is not None and sl_dist > 0:
            rr_i = abs(tp_v - entry_v) / sl_dist
            tp_profits.append(risk_usd * (1.0 / 3.0) * rr_i)
        else:
            tp_profits.append(0.0)

    total_profit_usd = sum(tp_profits)
    reward_pct = (total_profit_usd / balance * 100.0) if balance > 0 else 0.0

    sig_cls = "sig-buy" if signal_obj.decision == "BUY" else ("sig-sell" if signal_obj.decision == "SELL" else "sig-wait")

    st.markdown(
        f"""
        <div class="card">
          <div class="flex-row">
            <div><div class="muted">Signal Decision</div><div class="{sig_cls}">{signal_obj.decision}</div></div>
            <div style="text-align:right;">
              <div class="muted">Entry Point</div>
              <div class="mono-cyan">{fmt_
