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

st.set_page_config(page_title="XAUUSD SMC Analyzer", layout="wide")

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
    new_sl = (sl_v + delta) if sl_v is not None else live_price * (0.996 if signal.decision == "BUY" else 1.004)
    new_tp3 = (tp3_v + delta) if tp3_v is not None else live_price * (1.012 if signal.decision == "BUY" else 0.988)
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
                "reason": f"{signal.reason} (ریٹ {fmt_gold(live_price)} کے مطابق Sync)",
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
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    df["rsi_14"] = (100 - (100 / (1 + rs))).fillna(50)
    return df


def detect_full_smc(df: pd.DataFrame) -> dict:
    out = {
        "structure": "Range / Sideways",
        "fvgs": [],
        "order_blocks": [],
        "candle_reading": "Neutral",
    }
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
    if float(last_c["close"]) > float(recent.iloc[-12]["high"]):
        out["structure"] = "Bullish BOS"
    elif float(last_c["close"]) < float(recent.iloc[-12]["low"]):
        out["structure"] = "Bearish BOS"

    body_last = abs(float(last_c["close"]) - float(last_c["open"]))
    upper_wick = float(last_c["high"]) - max(float(last_c["open"]), float(last_c["close"]))
    lower_wick = min(float(last_c["open"]), float(last_c["close"])) - float(last_c["low"])
    if lower_wick > body_last * 1.8:
        out["candle_reading"] = "Bullish Rejection Wick"
    elif upper_wick > body_last * 1.8:
        out["candle_reading"] = "Bearish Rejection Wick"
    else:
        out["candle_reading"] = "Bullish Candle" if float(last_c["close"]) >= float(last_c["open"]) else "Bearish Candle"

    out["fvgs"] = out["fvgs"][-3:]
    out["order_blocks"] = out["order_blocks"][-3:]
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
    p = anchor_price - 8.0
    for i in range(45):
        t = now - pd.Timedelta(minutes=(44 - i) * mins)
        delta = ((i % 5) - 2) * 0.9 if i < 44 else (anchor_price - p)
        o = p
        c = anchor_price if i == 44 else max(100.0, p + delta)
        h = max(o, c) + 1.4
        l = min(o, c) - 1.4
        rows.append({"time": t, "open": o, "high": h, "low": l, "close": c, "volume": 0.0})
        p = c
    return enrich_df(pd.DataFrame(rows))


def render_signal_panel(signal_obj: TradeSignal, live_price: float, balance: float, risk_pct: float, lot_size: float, synced: bool, smc: dict):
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

    tp_profits = []
    for tp_v in [tp1_v, tp2_v, tp3_v]:
        if tp_v is not None and sl_dist > 0:
            tp_profits.append(risk_usd * (1.0 / 3.0) * (abs(tp_v - entry_v) / sl_dist))
        else:
            tp_profits.append(0.0)

    total_profit = sum(tp_profits)
    reward_pct = (total_profit / balance * 100.0) if balance > 0 else 0.0
    sig_cls = "sig-buy" if signal_obj.decision == "BUY" else ("sig-sell" if signal_obj.decision == "SELL" else "sig-wait")

    st.markdown(
        f"<div class='card'><div class='flex-row'>"
        f"<div><div class='muted'>Signal</div><div class='{sig_cls}'>{signal_obj.decision}</div></div>"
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
    if synced:
        st.caption("🔄 سگنل موجودہ MT5 ریٹ کے مطابق Sync کر دیا گیا ہے۔")
    st.caption(signal_obj.reason)


api_key = st.secrets.get("GEMINI_API_KEY")
td_key = st.secrets.get("TWELVEDATA_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

st.session_state.setdefault("tf_value", "15m")
tf = st.session_state["tf_value"]

# سب سے اوپر MT5 قیمت ان پٹ (تاکہ آپ کے بروکر کا ریٹ عین میچ کرے)
top1, top2, top3, top4, top5 = st.columns([1.4, 1.1, 1.1, 1.1, 1.1])
mt5_price = top1.number_input("MT5 GOLD Rate", min_value=100.0, value=3656.40, step=0.10, format="%.2f")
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

tab_live, tab_photo = st.tabs(["📡 Live SMC Analysis", "📷 Upload Photo SMC"])

with tab_live:
    signal_obj = None
    synced = False
    if api_key and st.button("Analyze Live XAUUSD", type="primary"):
        rows = df.tail(15)[["time", "open", "high", "low", "close", "ema_20", "ema_50", "rsi_14"]].assign(time=lambda x: x["time"].astype(str)).to_dict(orient="records")
        prompt = (
            f"Analyze XAUUSD ({tf}, {src}). LIVE PRICE: {live_price:.2f}. SMC: {smc}. "
            f"Return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, "
            f"risk_reward, risk_pct_recommended, market_structure, fvg_zone, order_block, liquidity_zone, "
            f"candle_reading, and short Urdu reason. Data: {rows}"
        )
        try:
            cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=TradeSignal)
            resp = generate_with_fallback(client, contents=[prompt], config=cfg)
            sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
            if sig:
                signal_obj, synced = sync_signal_to_live_price(sig, live_price, max_drift_pct=0.5)
                st.session_state["last_live_signal"] = (signal_obj.model_dump(), synced)
        except Exception as e:
            st.warning(f"AI سگنل نہیں آیا: {e}")

    if signal_obj is None and "last_live_signal" in st.session_state:
        d_raw, s_raw = st.session_state["last_live_signal"]
        signal_obj, synced = TradeSignal.model_validate(d_raw), bool(s_raw)

    col_chart, col_panel = st.columns([1.3, 1])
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
            tp1_v, tp2_v, tp3_v = compute_three_tps(signal_obj, live_price)
            for lbl, val, col in [
                ("ENTRY", entry_v, "#2dd4bf"),
                (f"SL ({price_to_pips(entry_v, sl_v):.1f}p)", sl_v, "#ef4444"),
                (f"TP1 ({price_to_pips(entry_v, tp1_v):.1f}p)", tp1_v, "#86efac"),
                (f"TP2 ({price_to_pips(entry_v, tp2_v):.1f}p)", tp2_v, "#4ade80"),
                (f"TP3 ({price_to_pips(entry_v, tp3_v):.1f}p)", tp3_v, "#16a34a"),
            ]:
                if val is not None:
                    fig.add_hline(y=val, line_dash="dash", line_width=1.2, line_color=col, annotation_text=f"{lbl} {val:.2f}", annotation_position="top left")
        fig.add_hline(y=live_price, line_dash="dot", line_width=1.2, line_color="#2dd4bf")
        tick_step = max(1, n // 4)
        fig.update_layout(
            uirevision=f"xauusd:{tf}", xaxis_rangeslider_visible=False, height=410,
            paper_bgcolor="#071212", plot_bgcolor="#071212", margin=dict(l=4, r=80, t=10, b=28), showlegend=False,
        )
        fig.update_xaxes(tickmode="array", tickvals=x_idx[::tick_step], ticktext=[x_labels[i] for i in x_idx[::tick_step]], gridcolor="rgba(45,212,191,0.08)")
        fig.update_yaxes(side="right", tickformat=".2f", gridcolor="rgba(45,212,191,0.08)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True})

    with col_panel:
        if signal_obj is not None:
            render_signal_panel(signal_obj, live_price, balance, risk_pct, lot_size, synced, smc)
        else:
            st.info(f"SMC: {smc['structure']} | Candles: {smc['candle_reading']} — اوپر Analyze Live XAUUSD دبائیں۔")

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
                    f"Analyze this XAUUSD chart using SMC, FVG, OB, liquidity, and candles. Reference rate: {live_price:.2f}. "
                    "Return BUY/SELL/WAIT, confidence_pct, entry_price, stop_loss, tp1, tp2, tp3, take_profit, "
                    "risk_reward, risk_pct_recommended, market_structure, fvg_zone, order_block, liquidity_zone, "
                    "candle_reading, and short Urdu reason.",
                ],
                config=cfg,
            )
            raw_sig = resp.parsed or (TradeSignal.model_validate_json(resp.text) if resp.text else None)
            if raw_sig:
                synced_sig, was_sync = sync_signal_to_live_price(raw_sig, live_price, max_drift_pct=0.5)
                render_signal_panel(synced_sig, live_price, balance, risk_pct, lot_size, was_sync, smc)

st.markdown("#### Timeframe")
tf_cols = st.columns(len(TIMEFRAMES))
for idx, t_item in enumerate(TIMEFRAMES):
    if tf_cols[idx].button(t_item, key=f"tf_{t_item}", type="primary" if tf == t_item else "secondary"):
        st.session_state["tf_value"] = t_item
        st.rerun()
