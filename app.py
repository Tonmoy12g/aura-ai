import asyncio
import io
import os
import re
import requests
import edge_tts
from gtts import gTTS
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
    raw_key = GROQ_API_KEY or GROK_API_KEY or GEMINI_API_KEY
    if not raw_key:
        return None, None
    if raw_key.startswith("gsk_"):
        return "groq", raw_key
    if raw_key.startswith("xai-"):
        return "xai", raw_key
    if raw_key.startswith("AIza"):
        return "gemini", raw_key
    if GROQ_API_KEY:
        return "groq", raw_key
    if GROK_API_KEY:
        return "xai", raw_key
    return "gemini", raw_key

def _discover_openai_compat_models(base_url: str, api_key: str, defaults: list) -> list:
    """Query /models on Groq or xAI to get live accessible models, falling back to defaults."""
    try:
        r = requests.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if r.status_code == 200:
            ids = [
                m["id"] for m in r.json().get("data", [])
                if isinstance(m, dict) and m.get("id")
                and not any(bad in m["id"].lower() for bad in ("whisper", "guard", "tts", "embed", "vision-preview"))
            ]
            # Prefer llama-3.3 / llama-3.1 / grok-3 / grok-2 / mixtral / gemma
            ids.sort(key=lambda x: (
                0 if any(k in x.lower() for k in ("llama-3.3", "grok-3", "grok-2", "llama-3.1-8b")) else 1,
                x
            ))
            if ids:
                return ids[:5]
    except Exception as ex:
        print("MODEL_DISCOVER_ERR:", repr(ex), flush=True)
    return defaults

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
            base_url = "https://api.groq.com/openai/v1" if provider == "groq" else "https://api.x.ai/v1"
            defaults = (
                ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]
                if provider == "groq"
                else ["grok-3-mini", "grok-3-latest", "grok-2-latest"]
            )
            models = _discover_openai_compat_models(base_url, api_key, defaults)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for item in history[-8:]:
                role = "assistant" if item.get("role") == "assistant" else "user"
                txt = (item.get("content") or "").strip()
                if txt:
                    messages.append({"role": role, "content": txt})
            if messages[-1]["content"] != user_msg:
                messages.append({"role": "user", "content": user_msg})
            for model in models:
                r = requests.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "messages": messages, "temperature": 0.7},
                    timeout=25,
                )
                if r.status_code == 200:
                    reply = r.json()["choices"][0]["message"]["content"]
                    return jsonify({"reply": reply})
                print(f"AI_ERR: {provider}/{model} -> {r.status_code}: {r.text[:200]}", flush=True)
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

async def _synthesize_edge_tts(text: str, voice_name: str) -> bytes:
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
    edge_voice = (
        ("bn-BD-PradeepNeural" if gender == "male" else "bn-BD-NabanitaNeural")
        if has_bangla
        else ("en-US-GuyNeural" if gender == "male" else "en-US-JennyNeural")
    )

    try:
        audio_bytes = asyncio.run(_synthesize_edge_tts(text, edge_voice))
        if audio_bytes:
            return send_file(io.BytesIO(audio_bytes), mimetype="audio/mpeg")
    except Exception as ex:
        print("EDGE_TTS_FALLBACK:", repr(ex), flush=True)

    # Reliable HTTPS fallback via gTTS (works cleanly on Render IPs without WebSocket 403)
    try:
        tts_obj = gTTS(text=text, lang=("bn" if has_bangla else "en"), slow=False)
        buf = io.BytesIO()
        tts_obj.write_to_fp(buf)
        buf.seek(0)
        return send_file(buf, mimetype="audio/mpeg")
    except Exception as ex2:
        print("GTTS_ERR:", repr(ex2), flush=True)
        return jsonify({"error": "TTS failed"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
