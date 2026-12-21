import re
import time
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

st.set_page_config(page_title="XAUUSD Strict SMC Gate", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #0b2421 0%, #050809 55%, #030506 100%);
        color: #e6f4f1;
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


def apply_strict_wait_gate(signal: TradeSignal, live_price: float, max_drift_pct: float = 0.35):
    if live_price <= 0 or signal.decision == "WAIT":
        return signal, False, ""

    entry_v = parse_price(signal.entry_price)
    tp3_v = parse_price(signal.tp3) or parse_price(signal.take_profit)

    if entry_v is None:
        return signal.model_copy(update={"decision": "WAIT", "reason": "Entry واضح نہیں، اس لیے WAIT۔"}), True, "Entry missing"

    drift_pct = abs(entry_v - live_price) / live_price * 100.0
    if drift_pct > max_drift_pct:
        return (
            signal.model_copy(
                update={
                    "decision": "WAIT",
                    "reason": f"لائیو ریٹ ({live_price:.2f}) اور Entry ({entry_v:.2f}) میں {drift_pct:.2f}% فرق ہے؛ پیچھے رہ جانے والی ٹریڈ منسوخ (WAIT)۔",
                }
            ),
            True,
            f"Drift {drift_pct:.2f}%",
        )

    if signal.decision == "SELL" and live_price < entry_v - 1.5:
        if tp3_v is not None and live_price <= tp3_v:
            return (
                signal.model_copy(
                    update={
                        "decision": "WAIT",
                        "reason": f"SELL ہدف ({tp3_v:.2f}) کے قریب/نیچے مارکیٹ نکل چکی ہے؛ اب WAIT کریں۔",
                    }
                ),
                True,
                "SELL past target",
            )

    if signal.decision == "BUY" and live_price > entry_v + 1.5:
        if tp3_v is not None and live_price >= tp3_v:
            return (
                signal.model_copy(
                    update={
                        "decision": "WAIT",
                        "reason": f"BUY ہدف ({tp3_v:.2f}) کے قریب/اوپر مارکیٹ نکل چکی ہے؛ اب WAIT کریں۔",
                    }
                ),
                True,
                "BUY past target",
            )

    return signal, False, ""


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
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    df["rsi_14"] = (100 - (100 / (1 + rs))).fillna(50)
    return df


def detect_full_smc(df: pd.DataFrame) -> dict:
    out = {"structure": "Range / Sideways", "fvgs": [], "order_blocks": [], "candle_reading": "Neutral"}
    if len(df) < 10:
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

    last_c = recent.iloc[-1]
    if float(last_c["close"]) > float(recent.iloc[-12]["high"]):
        out["structure"] = "Bullish BOS"
    elif float(last_c["close"]) < float(recent.iloc[-12]["low"]):
        out["structure"] = "Bearish BOS"

    out["candle_reading"] = "Bearish Drop" if float(last_c["close"]) < float(last_c["open"]) else "Bullish Push"
    out["fvgs"] = out["fvgs"][-3:]
    return out


@st.cache_data(ttl=10)
def try_fetch_twelvedata_gold(interval: str, api_key: str) -> pd.DataFrame | None:
    td_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
    try:
        r = requests.get(
            "https://api.twelvedata.com/time_series",
            params={"symbol": "XAU/USD", "interval": td_map.get(interval, "15min"), "outputsize": 80, "apikey": api_key},
            timeout=6,
        )
        r.raise_for_status()
        payload = r.json()
        values = payload.get("values")
        if not isinstance(values, list) or not values:
            return None
        df = pd.DataFrame(values)
        df["time"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("time").reset_index(drop=True)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        return enrich_df(df)
    except Exception:
        return None


def build_synthetic_gold_df(anchor_price: float, tf: str) -> pd.DataFrame:
    step_map = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
    mins = step_map.get(tf, 15)
    now = pd.Timestamp.utcnow().tz_localize(None)
    rows = []
    p = anchor_price + 10.0
    for i in range(45):
        t = now - pd.Timedelta(minutes=(44 - i) * mins)
        delta = ((i % 4) - 2.3) * 0.8 if i < 44 else (anchor_price - p)
        o = p
        c = anchor_price if i == 44 else max(100.0, p + delta)
        rows.append({"time": t, "open": o, "high": max(o, c) + 1.2, "low": min(o, c) - 1.2, "close": c, "volume": 0.0})
        p = c
    return enrich_df(pd.DataFrame(rows))


def render_signal_panel(signal_obj: TradeSignal, live_price: float, balance: float, risk_pct: float, lot_size: float, gated: bool, gate_reason: str, smc: dict):
    entry_v = parse_price(signal_obj.entry_price) or live_price
    sl_v = parse_price(signal_obj.stop_loss)
    tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, live_price)

    sl_pips = price_to_pips(entry_v, sl_v)
    tp1_pips = price_to_pips(entry_v, tp1_v)
    tp2_pips = price_to_pips(entry_v, tp2_v)
    tp3_pips = price_to_pips(entry_v, tp3_v)

    sl_dist = abs(entry_v - sl_v) if sl_v is not None else 0.0
    risk_usd = balance * (risk_pct / 100.0)
    est_loss = sl_dist * (100.0 * lot_size) if sl_dist > 0 else risk_usd

    tp_profits = [
        (risk_usd * (1.0 / 3.0) * (abs(tp_v - entry_v) / sl_dist)) if (tp_v is not None and sl_dist > 0) else 0.0
        for tp_v in [tp1_v, tp2_v, tp3_v]
    ]
    total_profit = sum(tp_profits)
    reward_pct = (total_profit / balance * 100.0) if balance > 0 else 0.0
    sig_cls = "sig-buy" if signal_obj.decision == "BUY" else ("sig-sell" if signal_obj.decision == "SELL" else "sig-wait")
    label_txt = "NO / WAIT" if signal_obj.decision == "WAIT" else signal_obj.decision

    st.markdown(
        f"<div class='card'><div class='flex-row'>"
        f"<div><div class='muted'>Signal</div><div class='{sig_cls}'>{label_txt}</div></div>"
        f"<div style='text-align:right;'><div class='muted'>Entry</div>"
        f"<div class='mono-cyan'>{fmt_gold(entry_v)}</div>"
        f"<div class='muted'>Conf {max(1, min(99, int(signal_obj.confidence_pct)))}% · R:R {signal_obj.risk_reward}</div></div>"
        "</div></div>"
        "<div class='sl-card'><div class='flex-row'>"
        f"<div><div class='title-sm'>SL (Stop Loss)</div><div class='muted'>{sl_pips:.1f} pips · Risk {risk_pct:.2f}% (-${est_loss:.2f})</div></div>"
        f"<div class='mono-red'>{fmt_gold(sl_v)}</div></div></div>"
        "<div class='tp-card'><div class='title-sm' style='margin-bottom:8px;'>TP Target (3 برابر حصے)</div>"
        f"<div class='flex-row'><span class='muted'>TP1 (33% · {tp1_pips:.1f}p · +${tp_profits[0]:.2f})</span><span class='mono-green'>{fmt_gold(tp1_v)}</span></div>"
        "<hr style='border-color:rgba(255,255,255,0.08);margin:6px 0;'>"
        f"<div class='flex-row'><span class='muted'>TP2 (33% · {tp2_pips:.1f}p · +${tp_profits[1]:.2f})</span><span class='mono-green'>{fmt_gold(tp2_v)}</span></div>"
        "<hr style='border-color:rgba(255,255,255,0.08);margin:6px 0;'>"
        f"<div class='flex-row'><span class='title-sm'>TP3 Final (34% · {tp3_pips:.1f}p · +${tp_profits[2]:.2f})</span><span class='mono-green'>{fmt_gold(tp3_v)}</span></div></div>"
        "<div class='card'><div class='flex-row'>"
        f"<div><div class='title-sm'>Profit / Risk %</div><div class='muted'>Risk {risk_pct:.2f}% vs Reward +{reward_pct:.2f}%</div></div>"
        f"<div class='mono-green'>+${total_profit:.2f}</div></div>"
        "<hr style='border-color:rgba(255,255,255,0.08);margin:8px 0;'>"
        f"<div class='muted'><b>SMC:</b> {signal_obj.market_structure} ({smc['structure']})</div>"
        f"<div class='muted'><b>FVG:</b> {signal_obj.fvg_zone} | <b>OB:</b> {signal_obj.order_block}</div>"
        f"<div class='muted'><b>Liq:</b> {signal_obj.liquidity_zone} | <b>Candles:</b> {signal_obj.candle_reading}</div></div>",
        unsafe_allow_html=True,
    )
    if gated:
        st.warning(f"⛔ Strict Gate: {gate_reason} — اس لیے سگنل WAIT کر دیا گیا ہے۔")
    st.caption(signal_obj.reason)


api_key = st.secrets.get("GEMINI_API_KEY")
td_key = st.secrets.get("TWELVEDATA_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

st.session_state.setdefault("tf_value", "15m")
tf = st.session_state["tf_value"]

top1, top2, top3, top4, top5 = st.columns([1.4, 1.1, 1.1, 1.1, 1.1])
mt5_price = top1.number_input("MT5 GOLD Rate", min_value=100.0, value=3634.75, step=0.10, format="%.2f")
balance = top2.number_input("Balance ($)", min_value=50.0, value=1000.0, step=50.0)
risk_pct = top3.number_input("Risk %", min_value=0.1, max_value=10.0, value=1.0, step=0.25)
lot_size = top4.number_input("Lot Size", min_value=0.01, max_value=10.0, value=0.01, step=0.01)
if top5.button("Clear Cache"):
    st.cache_data.clear()
    st.rerun()

df_td = try_fetch_twelvedata_gold(tf, td_key) if td_key else None
if df_td is not None and not df_td.empty:
    df = df_td.copy()
    src = "Twelve Data XAU/USD"
else:
    df = build_synthetic_gold_df(float(mt5_price), tf)
    src = "MT5 Manual Sync"

live_price = float(mt5_price) if src == "MT5 Manual Sync" else float(df.iloc[-1]["close"])
st.markdown(
    f"<div class='card'><div class='flex-row'>"
    f"<div><span class='title-sm'>LIVE XAUUSD</span> <span class='muted'>({src} · {tf})</span></div>"
    f"<div class='mono-cyan'>{live_price:.2f}</div>"
    "</div></div>",
    unsafe_allow_html=True,
)
smc = detect_full_smc(df)

tab_photo, tab_live = st.tabs(["📷 Upload Photo SMC", "📡 Live SMC Analysis"])

with tab_photo:
    uploaded = st.file_uploader("MT5 چارٹ کی تصویر اپلوڈ کریں", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded MT5 Chart", use_container_width=True)
        if st.button("Analyze Photo", type="primary") and client:
            cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
            resp = generate_with_fallback(
                client,
                contents=[
                    types.Part.from_bytes(data=uploaded.getvalue(), mime_type=uploaded.type or "image/png"),
                    f"Analyze this XAUUSD chart using SMC, FVG, OB, liquidity, and candles. CURRENT LIVE RATE IS {live_price:.2f}. "
                    f"If price has already moved past a SELL/BUY setup or is outside ±0.35% of {live_price:.2f}, return WAIT. "
                    "Return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, "
                    "risk_reward, risk_pct_recommended, market_structure, fvg_zone, order_block, liquidity_zone, "
                    "candle_reading, and short Urdu reason.",
                ],
                config=cfg,
            )
            raw_sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
            if raw_sig:
                gated_sig, was_gated, gate_reason = apply_strict_wait_gate(raw_sig, live_price, max_drift_pct=0.35)
                render_signal_panel(gated_sig, live_price, balance, risk_pct, lot_size, was_gated, gate_reason, smc)

with tab_live:
    signal_obj = None
    gated = False
    gate_reason = ""
    if api_key and st.button("Analyze Live XAUUSD", type="primary"):
        rows = df.tail(15)[["time", "open", "high", "low", "close", "ema_20", "ema_50", "rsi_14"]].assign(time=lambda x: x["time"].astype(str)).to_dict(orient="records")
        prompt = (
            f"Analyze XAUUSD ({tf}, {src}). LIVE RATE: {live_price:.2f}. SMC: {smc}. "
            f"If no valid fresh setup exists near {live_price:.2f}, return WAIT. "
            f"Return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, "
            f"risk_reward, risk_pct_recommended, market_structure, fvg_zone, order_block, liquidity_zone, "
            f"candle_reading, and short Urdu reason. Data: {rows}"
        )
        try:
            cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
            resp = generate_with_fallback(client, contents=[prompt], config=cfg)
            raw_sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
            if raw_sig:
                signal_obj, gated, gate_reason = apply_strict_wait_gate(raw_sig, live_price, max_drift_pct=0.35)
        except Exception as e:
            st.warning(f"AI سگنل نہیں آیا: {e}")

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
    fig.add_hline(y=live_price, line_dash="dot", line_width=1.2, line_color="#2dd4bf")
    tick_step = max(1, n // 4)
    fig.update_layout(
        uirevision=f"xauusd:{tf}", xaxis_rangeslider_visible=False, height=400,
        paper_bgcolor="#071212", plot_bgcolor="#071212", margin=dict(l=4, r=80, t=10, b=28), showlegend=False,
    )
    fig.update_xaxes(tickmode="array", tickvals=x_idx[::tick_step], ticktext=[x_labels[i] for i in x_idx[::tick_step]], gridcolor="rgba(45,212,191,0.08)")
    fig.update_yaxes(side="right", tickformat=".2f", gridcolor="rgba(45,212,191,0.08)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True})

    if signal_obj is not None:
        render_signal_panel(signal_obj, live_price, balance, risk_pct, lot_size, gated, gate_reason, smc)

st.markdown("#### Timeframe")
tf_cols = st.columns(len(TIMEFRAMES))
for idx, t_item in enumerate(TIMEFRAMES):
    if tf_cols[idx].button(t_item, key=f"tf_{t_item}", type="primary" if tf == t_item else "secondary"):
        st.session_state["tf_value"] = t_item
        st.rerun()
