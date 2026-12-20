from typing import Literal
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel

st.set_page_config(page_title="AI Trading Signal Analyzer", layout="centered")
st.title("AI Trading Signal Analyzer")


class TradeSignal(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT"]
    entry_price: str
    stop_loss: str
    take_profit: str
    risk_reward: str
    reason: str


api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Streamlit Secrets میں GEMINI_API_KEY سیٹ نہیں ہے۔")
    st.stop()

uploaded_file = st.file_uploader(
    "چارٹ کی تصویر اپلوڈ کریں",
    type=["png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    st.image(uploaded_file, caption="اپلوڈ شدہ چارٹ", use_container_width=True)

    if st.button("تجزیہ کریں"):
        with st.spinner("چارٹ کا تجزیہ ہو رہا ہے..."):
            client = genai.Client(api_key=api_key)
            image_bytes = uploaded_file.getvalue()
            mime_type = uploaded_file.type or "image/jpeg"

            prompt = (
                "You are an expert technical trading analyst. Analyze this trading chart image "
                "using price action, market structure, liquidity, and Fair Value Gaps (FVG). "
                "Return JSON matching TradeSignal with concise reason in Urdu."
            )

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TradeSignal,
                ),
            )

            signal = TradeSignal.model_validate_json(response.text)
            st.subheader("نتیجہ")
            st.write(f"**فیصلہ:** {signal.decision}")
            st.write(f"**اینٹری:** {signal.entry_price}")
            st.write(f"**اسٹاپ لاس:** {signal.stop_loss}")
            st.write(f"**ٹیک پرافٹ:** {signal.take_profit}")
            st.write(f"**رسک ریوارڈ:** {signal.risk_reward}")
            st.write(f"**وجہ:** {signal.reason}")
