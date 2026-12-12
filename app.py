import asyncio
import io
import os
import re
import requests
import edge_tts
from gtts import gTTS
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

app = Flask(__name__)

# Reuse TCP/TLS connections across requests to cut API handshake latency
HTTP_SESSION = requests.Session()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROK_API_KEY = (os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or "").strip()
FISH_API_KEY = os.getenv("FISH_API_KEY", "").strip()
FISH_VOICE_ID = os.getenv("FISH_VOICE_ID", "5a2f634843b94192a1c9859d715f1632").strip()
FISH_MODEL = os.getenv("FISH_MODEL", "s3-pro-free").strip()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "j5PhP1QJv2DvlhRv3mEv").strip()
CREATOR_NAME = os.getenv("CREATOR_NAME", "Tonmoy (তন্ময়)").strip()
CREATOR_LOCATION = os.getenv("CREATOR_LOCATION", "খালিশপুর, খুলনা").strip()

SYSTEM_PROMPT = (
    f"You are KAIRO (কাইরো), a smart, helpful AI assistant created by {CREATOR_NAME} from {CREATOR_LOCATION}.\n"
    f"STRICT RULES:\n"
    f"1. Understand Bengali, English, and Banglish (Bengali written in English letters like 'kmn aso', 'asen mane', 'ki koro') naturally.\n"
    f"2. Answer the user's actual message directly in 1 to 2 short, clear sentences.\n"
    f"3. NEVER repeat your previous answer and NEVER mention {CREATOR_NAME} or {CREATOR_LOCATION} unless the user specifically asks who created or owns you. If asked, reply in natural Bengali like: আমাকে তৈরি করেছেন {CREATOR_NAME}, যিনি খুলনার খালিশপুরে থাকেন। (NEVER say 'থেকে আসেন' or 'আমার মালিক').\n"
    f"4. Reply in clean Bengali script (writing your name as কাইরো) when the user writes in Bengali or Banglish, or in English when they write in English, with no excessive emojis."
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

def _pick_best_models(base_url: str, api_key: str, preferred: list) -> list:
    """Return accessible models prioritized strictly in preferred order."""
    try:
        r = HTTP_SESSION.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if r.status_code == 200:
            available = {
                m["id"] for m in r.json().get("data", [])
                if isinstance(m, dict) and m.get("id")
            }
            ordered = [m for m in preferred if m in available]
            if ordered:
                return ordered
            fallback = [
                mid for mid in available
                if any(k in mid.lower() for k in ("llama-3.3", "llama-4", "llama-3.1", "grok-3", "grok-2", "qwen", "gemma2"))
                and not any(bad in mid.lower() for bad in ("guard", "whisper", "tts", "prompt"))
            ]
            if fallback:
                return sorted(fallback)[:3]
    except Exception as ex:
        print("MODEL_DISCOVER_ERR:", repr(ex), flush=True)
    return preferred

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    history = data.get("history") or []
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    provider, api_key = _detect_provider()
    if not api_key:
        return jsonify({"reply": f"আমি কাইরো ({CREATOR_NAME}, {CREATOR_LOCATION})।"})

    try:
        if provider in ("groq", "xai"):
            base_url = "https://api.groq.com/openai/v1" if provider == "groq" else "https://api.x.ai/v1"
            preferred = (
                [
                    "llama-3.3-70b-versatile",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                    "llama-3.1-8b-instant",
                ]
                if provider == "groq"
                else ["grok-3-mini", "grok-3-latest", "grok-2-latest"]
            )
            models = _pick_best_models(base_url, api_key, preferred)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for item in history[-6:]:
                role = "assistant" if item.get("role") == "assistant" else "user"
                txt = (item.get("content") or "").strip()
                if txt:
                    messages.append({"role": role, "content": txt})
            if messages[-1]["content"] != user_msg:
                messages.append({"role": "user", "content": user_msg})

            for model in models:
                r = HTTP_SESSION.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": 0.6,
                        "frequency_penalty": 0.5,
                        "max_tokens": 160,
                    },
                    timeout=20,
                )
                if r.status_code == 200:
                    reply = r.json()["choices"][0]["message"]["content"].strip()
                    return jsonify({"reply": reply})
                print(f"AI_ERR: {provider}/{model} -> {r.status_code}: {r.text[:200]}", flush=True)
            return jsonify({"reply": "দুঃখিত, এই মুহূর্তে উত্তর দেওয়া যাচ্ছে না।"})

        contents = []
        for item in history[-6:]:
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
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 150},
            }
            r = HTTP_SESSION.post(url, json=payload, timeout=20)
            if r.status_code == 200:
                reply = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                return jsonify({"reply": reply})
            print(f"AI_ERR: gemini/{g_model} -> {r.status_code}: {r.text[:200]}", flush=True)
        return jsonify({"reply": "দুঃখিত, এই মুহূর্তে উত্তর দেওয়া যাচ্ছে না।"})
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

@app.route("/api/tts", methods=["GET", "POST"])
def tts():
    if request.method == "GET":
        raw_text = (request.args.get("text") or "").strip()[:800]
        gender = (request.args.get("gender") or "female").strip().lower()
    else:
        data = request.get_json(silent=True) or {}
        raw_text = (data.get("text") or "").strip()[:800]
        gender = (data.get("gender") or "female").strip().lower()

    text = re.sub(r"[\*\_`#]+", "", raw_text).strip()
    if not text:
        return jsonify({"error": "Empty text"}), 400

    has_bangla = bool(re.search(r"[\u0980-\u09FF]", text))

    # 1. Fish Audio S3 Pro Free with live chunk streaming for fast playback start
    if FISH_API_KEY:
        try:
            fish_payload = {
                "text": text,
                "format": "mp3",
                "mp3_bitrate": 64,
                "sample_rate": 32000,
                "chunk_length": 150,
                "latency": "balanced",
                "normalize": True,
            }
            if FISH_VOICE_ID:
                fish_payload["reference_id"] = FISH_VOICE_ID

            fish_res = HTTP_SESSION.post(
                "https://api.fish.audio/v1/tts",
                headers={
                    "Authorization": f"Bearer {FISH_API_KEY}",
                    "Content-Type": "application/json",
                    "model": FISH_MODEL or "s3-pro-free",
                },
                json=fish_payload,
                stream=True,
                timeout=25,
            )
            if fish_res.status_code == 200:
                def generate():
                    try:
                        for chunk in fish_res.iter_content(chunk_size=4096):
                            if chunk:
                                yield chunk
                    finally:
                        fish_res.close()

                return Response(
                    stream_with_context(generate()),
                    mimetype="audio/mpeg",
                    headers={"Cache-Control": "no-cache"},
                )
            print("FISH_ERR:", fish_res.status_code, fish_res.text[:180], flush=True)
            fish_res.close()
        except Exception as ex:
            print("FISH_EXC:", repr(ex), flush=True)

    # 2. ElevenLabs (if ELEVENLABS_API_KEY is set on Render)
    if ELEVENLABS_API_KEY:
        try:
            el_url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
            el_res = HTTP_SESSION.post(
                el_url,
                headers={"xi-api-key": ELEVENLABS_API_KEY, "Content-Type": "application/json"},
                json={"text": text, "model_id": "eleven_multilingual_v2"},
                stream=True,
                timeout=20,
            )
            if el_res.status_code == 200:
                def generate_el():
                    try:
                        for chunk in el_res.iter_content(chunk_size=4096):
                            if chunk:
                                yield chunk
                    finally:
                        el_res.close()

                return Response(stream_with_context(generate_el()), mimetype="audio/mpeg")
            print("ELEVENLABS_ERR:", el_res.status_code, el_res.text[:150], flush=True)
            el_res.close()
        except Exception as ex:
            print("ELEVENLABS_EXC:", repr(ex), flush=True)

    edge_voice = (
        ("bn-BD-PradeepNeural" if gender == "male" else "bn-BD-NabanitaNeural")
        if has_bangla
        else ("en-US-GuyNeural" if gender == "male" else "en-US-JennyNeural")
    )

    # 3. Edge-TTS Neural Voice
    try:
        audio_bytes = asyncio.run(_synthesize_edge_tts(text, edge_voice))
        if audio_bytes:
            return send_file(io.BytesIO(audio_bytes), mimetype="audio/mpeg")
    except Exception:
        pass

    # 4. Fallback gTTS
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
