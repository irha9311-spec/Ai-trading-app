import time
from typing import Literal

import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

st.set_page_config(page_title="AI Trading Signal Analyzer")
st.title("AI Trading Signal Analyzer")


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


api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Streamlit Secrets میں GEMINI_API_KEY موجود نہیں ہے۔")
    st.stop()

client = genai.Client(api_key=api_key)

uploaded_file = st.file_uploader(
    "چارٹ کی تصویر اپلوڈ کریں",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="اپلوڈ شدہ چارٹ", use_container_width=True)

    if st.button("تجزیہ کریں"):
        image_bytes = uploaded_file.getvalue()
        mime_type = uploaded_file.type or "image/png"

        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            (
                "اس ٹریڈنگ چارٹ کا تجزیہ کریں اور BUY، SELL یا WAIT میں سے "
                "فیصلہ، entry_price، stop_loss، take_profit، risk_reward اور "
                "مختصر reason دیں۔"
            ),
        ]

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TradeSignal,
        )

        try:
            response = generate_with_fallback(
                client,
                contents=contents,
                config=config,
            )
        except Exception:
            st.error(
                "سرور عارضی طور پر مصروف ہے، براہِ کرم 30 سیکنڈ بعد دوبارہ دبائیں۔"
            )
            st.stop()

        signal = response.parsed
        if signal is None and response.text:
            signal = TradeSignal.model_validate_json(response.text)

        if signal is None:
            st.error("سگنل پارس نہیں ہو سکا، براہِ کرم دوبارہ کوشش کریں۔")
            st.stop()

        st.subheader(f"فیصلہ: {signal.decision}")
        st.write(f"**Entry Price:** {signal.entry_price}")
        st.write(f"**Stop Loss:** {signal.stop_loss}")
        st.write(f"**Take Profit:** {signal.take_profit}")
        st.write(f"**Risk / Reward:** {signal.risk_reward}")
        st.write(f"**وجہ:** {signal.reason}")
        st.caption("نوٹ: یہ صرف تجزیہ ہے، مالی مشورہ نہیں۔")
