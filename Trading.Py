import os
from google import genai
from google.genai import types
from pydantic import BaseModel

# यहाँ आपकी Gemini API Key पहले से लगी हुई है
API_KEY = "AQ.Ab8RN6lLjqRmf9iRbo4swkkxk0C5IW59eG0afKw54nUTjHIDAg"

class TradeSignal(BaseModel):
    decision: str          # BUY, SELL, या WAIT
    entry_price: str       # एंट्री लेवल
    stop_loss: str         # स्टॉप लॉस (SL)
    take_profit: str       # टेक प्रॉफिट (TP)
    risk_reward: str       # रिस्क-रिवॉर्ड रेशियो
    reason: str            # संक्षिप्त कारण

def analyze_chart(image_path: str):
    client = genai.Client(api_key=API_KEY)

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_type = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"

    prompt = (
        "You are an expert technical trading analyst. Analyze this trading chart image "
        "using price action, market structure, liquidity, and Fair Value Gaps (FVG). "
        "Provide a clear trading decision (BUY, SELL, or WAIT) with Entry, Stop Loss, "
        "Take Profit, Risk-to-Reward ratio, and a brief explanation."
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

    print("\n--- AI Trading Analysis ---")
    print(response.text)

if __name__ == "__main__":
    print("AI Trading Bot तैयार है!")
    path = input("चार्ट की इमेज का पाथ (Path) डालें (जैसे /sdcard/Download/chart.jpg): ").strip()
    if os.path.exists(path):
        analyze_chart(path)
    else:
        print("फाइल नहीं मिली! कृपया सही इमेज पाथ डालें।")
