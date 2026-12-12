import asyncio
import io
import os
import re
import requests
import edge_tts
from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROK_API_KEY = (os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or "").strip()
CREATOR_NAME = os.getenv("CREATOR_NAME", "Tonmoy (তন্ময়)").strip()
CREATOR_LOCATION = os.getenv("CREATOR_LOCATION", "Khulna, Bangladesh (খুলনা, বাংলাদেশ)").strip()

SYSTEM_PROMPT = (
    f"You are AURA AI, a smart, friendly, futuristic personal voice & chat AI assistant. "
    f"You were created by {CREATOR_NAME} from {CREATOR_LOCATION}. "
    f"If anyone asks who created you, who made you, who owns you, or about your developer, "
    f"always proudly say that you were created by {CREATOR_NAME} from {CREATOR_LOCATION}. "
    f"Reply naturally in the user's language (Bengali or English). Keep answers clear, natural, and voice-friendly."
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return "OK", 200

def _detect_provider():
    """Auto-detect Groq (gsk_), xAI Grok (xai-), or Gemini API key regardless of env var name."""
    raw_key = GROQ_API_KEY or GROK_API_KEY or GEMINI_API_KEY
    if not raw_key:
        return None, None
    if raw_key.startswith("gsk_"):
        return "groq", raw_key
    if raw_key.startswith("xai-"):
        return "xai", raw_key
    if GROQ_API_KEY and not raw_key.startswith("AIza"):
        return "groq", raw_key
    if GROK_API_KEY and not raw_key.startswith("AIza"):
        return "xai", raw_key
    return "gemini", raw_key

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    history = data.get("history") or []
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    provider, api_key = _detect_provider()
    if not api_key:
        return jsonify({"reply": f"আমি AURA AI ({CREATOR_NAME}, {CREATOR_LOCATION})। Render-এ GROQ_API_KEY বা GEMINI_API_KEY সেট করলে লাইভ উত্তর চালু হবে!"})

    try:
        if provider in ("groq", "xai"):
            url = (
                "https://api.groq.com/openai/v1/chat/completions"
                if provider == "groq"
                else "https://api.x.ai/v1/chat/completions"
            )
            models = (
                ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
                if provider == "groq"
                else ["grok-3-mini", "grok-3-latest", "grok-2-latest"]
            )
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for item in history[-8:]:
                role = "assistant" if item.get("role") == "assistant" else "user"
                txt = (item.get("content") or "").strip()
                if txt:
                    messages.append({"role": role, "content": txt})
            if messages[-1]["content"] != user_msg:
                messages.append({"role": "user", "content": user_msg})
            last_err = ""
            for model in models:
                r = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "messages": messages, "temperature": 0.7},
                    timeout=25,
                )
                if r.status_code == 200:
                    reply = r.json()["choices"][0]["message"]["content"]
                    return jsonify({"reply": reply})
                last_err = f"{provider}/{model} -> {r.status_code}: {r.text[:200]}"
                print("AI_ERR:", last_err, flush=True)
            return jsonify({"reply": "দুঃখিত, API Key বা মডেল সেটিংসে সমস্যা হচ্ছে—Render Logs চেক করুন।"})

        contents = []
        for item in history[-8:]:
            role = "model" if item.get("role") == "assistant" else "user"
            txt = (item.get("content") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})
        if not contents or contents[-1]["parts"][0]["text"] != user_msg:
            contents.append({"role": "user", "parts": [{"text": user_msg}]})

        for g_model in ["gemini-2.5-flash", "gemini-2.0-flash"]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent?key={api_key}"
            payload = {
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents
            }
            r = requests.post(url, json=payload, timeout=25)
            if r.status_code == 200:
                reply = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                return jsonify({"reply": reply})
            print(f"AI_ERR: gemini/{g_model} -> {r.status_code}: {r.text[:200]}", flush=True)
        return jsonify({"reply": "দুঃখিত, API Key বা মডেল সেটিংসে সমস্যা হচ্ছে—Render Logs চেক করুন।"})
    except Exception as ex:
        print("AI_EXCEPTION:", repr(ex), flush=True)
        return jsonify({"reply": "দুঃখিত, নেটওয়ার্ক সমস্যার কারণে উত্তর আনা যায়নি।"})

async def _synthesize_neural_tts(text: str, voice_name: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice_name)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()

@app.route("/api/tts", methods=["POST"])
def tts():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()[:1200]
    gender = (data.get("gender") or "female").strip().lower()
    if not text:
        return jsonify({"error": "Empty text"}), 400

    has_bangla = bool(re.search(r"[\u0980-\u09FF]", text))
    if has_bangla:
        voice = "bn-BD-PradeepNeural" if gender == "male" else "bn-BD-NabanitaNeural"
    else:
        voice = "en-US-GuyNeural" if gender == "male" else "en-US-JennyNeural"

    try:
        audio_bytes = asyncio.run(_synthesize_neural_tts(text, voice))
        return send_file(io.BytesIO(audio_bytes), mimetype="audio/mpeg")
    except Exception as ex:
        print("TTS_ERR:", repr(ex), flush=True)
        return jsonify({"error": "TTS failed"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
