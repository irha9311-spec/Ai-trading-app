def get_pip_size(kind: str, code: str, price: float) -> float:
    code_up = code.upper()
    if kind in ("mt5_gold", "futures") or "XAU" in code_up or "PAXG" in code_up:
        return 0.1  # گولڈ میں عام طور پر 0.1 = 1 pip
    if "JPY" in code_up:
        return 0.01
    if kind in ("metal_fx", "fx_rate"):
        return 0.0001
    if price >= 100:
        return 1.0  # BTC وغیرہ کے لیے $1 موو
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
    """صرف ایک فائنل TP3 لیتا ہے اور اس کے اندر 3 برابر TPs (1/3, 2/3, 3/3) بناتا ہے"""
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
