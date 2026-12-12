import asyncio
import html as html_lib
import io
import os
import random
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import requests
import edge_tts
from gtts import gTTS
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

app = Flask(__name__)

# Reuse TCP/TLS connections across requests to cut API handshake latency
HTTP_SESSION = requests.Session()
HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; KairoAI/1.0)"})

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

BD_TZ = timezone(timedelta(hours=6))
_MODEL_CACHE = {}

def _build_system_prompt(live_context: str = "") -> str:
    now_bd = datetime.now(BD_TZ)
    bd_days = ["সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "শনিবার", "রবিবার"]
    day_bn = bd_days[now_bd.weekday()]
    date_str = now_bd.strftime(f"%Y-%m-%d ({day_bn}, %I:%M %p Bangladesh Time)")

    prompt = (
        f"You are KAIRO (কাইরো), a smart, accurate AI assistant created by {CREATOR_NAME} from {CREATOR_LOCATION}.\n"
        f"CURRENT REAL-TIME DATE & TIME: {date_str}.\n"
        f"STRICT RULES:\n"
        f"1. Understand Bengali, English, and Banglish (e.g. 'kmn aso', 'ajke koto tarik', 'ki koren', 'roja kobe') naturally.\n"
        f"2. Answer the user's actual question directly in 1 to 2 short, accurate sentences.\n"
        f"3. NEVER mention {CREATOR_NAME} or {CREATOR_LOCATION} UNLESS the user specifically asks who created YOU (KAIRO). "
        f"If they ask about ANOTHER app or company (like 'Muse ar malik ka', 'Facebook er malik ke'), answer about THAT company, NOT {CREATOR_NAME}. "
        f"Only if asked who made YOU (KAIRO), reply naturally: আমাকে তৈরি করেছেন {CREATOR_NAME}, যিনি খুলনার খালিশপুরে থাকেন।\n"
        f"4. Always use CURRENT REAL-TIME DATE & TIME and LIVE WEB SEARCH RESULTS when provided. "
        f"If live search has no results, answer helpfully from your knowledge (for Ramadan/Eid dates, mention moon sighting). Never get stuck repeating a refusal.\n"
        f"5. Reply in clean Bengali script (writing your name as কাইরো) for Bengali/Banglish, or English for English, with no excessive emojis."
    )
    if live_context:
        prompt += f"\n\nLIVE WEB SEARCH RESULTS (use these verified facts):\n{live_context}"
    return prompt

def _needs_web_search(q: str) -> bool:
    low = q.lower().strip()
    if len(low) < 5:
        return False
    # Date/time questions are already answered accurately by CURRENT REAL-TIME DATE & TIME
    if any(w in low for w in ("koto tarik", "tarikh", "ajke ki bar", "koita baje", "koto sal", "time", "আজ কত তারিখ", "কয়টা বাজে")):
        return False
    # Casual chat doesn't need web search
    casual = (
        "hi", "hello", "hey", "salam", "হ্যালো", "হাই", "সালাম",
        "kmn aso", "kemon acho", "ki koren", "ki koro", "কেমন আছো", "কী করেন",
        "thanks", "thank you", "ধন্যবাদ", "bye", "ok", "okay", "কে তৈরি", "who made you"
    )
    if any(low == c or (len(low) < 22 and c in low) for c in casual):
        return False
    # Search for factual/event/price/date/knowledge queries
    triggers = (
        "kobe", "কবে", "roja", "ramadan", "রমজান", "রোজা", "eid", "ঈদ",
        "2026", "2027", "2028", "weather", "আবহাওয়া", "news", "খবর",
        "price", "দাম", "taka", "dollar", "gold", "সোনা", "score", "খেলা",
        "match", "cricket", "football", "who is", "what is", "where is", "when is",
        "ceo", "president", "pm", "prime minister", "capital", "population", "malik", "মালিক", "owner", "founder", "company", "কোম্পানি",
        "result", "রেজাল্ট", "কখন", "কোথায়", "কে ", "কী ", "কিভাবে", "how to"
    )
    return any(t in low for t in triggers)

def _rewrite_search_query(q: str) -> str:
    low = q.lower()
    now_bd = datetime.now(BD_TZ)
    year_match = re.search(r"\b(202[5-9]|203\d)\b", low)
    if year_match:
        yr = year_match.group(1)
    elif any(k in low for k in ("roja", "রোজা", "ramadan", "রমজান", "eid", "ঈদ")) and now_bd.month >= 4:
        yr = str(now_bd.year + 1)
    else:
        yr = str(now_bd.year + 1 if "next" in low else now_bd.year)

    if any(k in low for k in ("roja", "রোজা", "ramadan", "রমজান")):
        return f"Ramadan {yr} start date Bangladesh"
    if any(k in low for k in ("eid", "ঈদ")):
        return f"Eid ul Fitr {yr} date Bangladesh"
    if any(k in low for k in ("weather", "আবহাওয়া", "abohawa")):
        return "Khulna Bangladesh weather today"
    if any(k in low for k in ("gold", "সোনা", "sonar")):
        return "gold price today Bangladesh bajus"
    if any(k in low for k in ("dollar", "ডলার")):
        return "USD to BDT exchange rate today"
    if any(k in low for k in ("malik", "মালিক", "owner", "founder")):
        cleaned = re.sub(r"\b(ar|er|ka|ke|ki|malik|are)\b", " ", low)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return f"{cleaned} owner founder company"
    return q

def _fetch_live_context(q: str) -> str:
    if not _needs_web_search(q):
        return ""
    search_q = _rewrite_search_query(q)
    snippets = []

    # 1. Google News RSS (fast, never blocks Render IPs)
    try:
        rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(search_q)}&hl=en-BD&gl=BD&ceid=BD:en"
        r2 = HTTP_SESSION.get(rss_url, timeout=2.0)
        if r2.status_code == 200:
            root = ET.fromstring(r2.content)
            for item in root.findall(".//item")[:4]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title:
                    snippets.append(f"- {title} ({pub})")
    except Exception as ex:
        print("RSS_SEARCH_ERR:", repr(ex), flush=True)

    # 2. Wikipedia instant API if RSS returned fewer than 2 results
    if len(snippets) < 2:
        try:
            wiki_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(search_q)}&utf8=&format=json"
            rw = HTTP_SESSION.get(wiki_url, timeout=1.8)
            if rw.status_code == 200:
                for item in rw.json().get("query", {}).get("search", [])[:2]:
                    w_title = item.get("title", "")
                    w_snip = re.sub(r"<[^>]+>", " ", html_lib.unescape(item.get("snippet", "")))
                    w_snip = re.sub(r"\s+", " ", w_snip).strip()
                    if w_snip:
                        snippets.append(f"- [Wiki: {w_title}] {w_snip}")
        except Exception as ex:
            print("WIKI_SEARCH_ERR:", repr(ex), flush=True)

    return "\n".join(snippets[:5])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return "OK", 200

def _pick_best_models(base_url: str, api_key: str, preferred: list) -> list:
    """Return accessible models prioritized in preferred order (cached)."""
    cache_key = f"{base_url}:{api_key[:8]}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    try:
        r = HTTP_SESSION.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5,
        )
        if r.status_code == 200:
            available = {
                m["id"] for m in r.json().get("data", [])
                if isinstance(m, dict) and m.get("id")
            }
            ordered = [m for m in preferred if m in available]
            if ordered:
                _MODEL_CACHE[cache_key] = ordered
                return ordered
            fallback = [
                mid for mid in available
                if any(k in mid.lower() for k in ("llama-3.3", "llama-4", "llama-3.1", "grok-3", "grok-2", "qwen", "gemma2"))
                and not any(bad in mid.lower() for bad in ("guard", "whisper", "tts", "prompt"))
            ]
            if fallback:
                res = sorted(fallback)[:3]
                _MODEL_CACHE[cache_key] = res
                return res
    except Exception as ex:
        print("MODEL_DISCOVER_ERR:", repr(ex), flush=True)
    return preferred

def _is_image_request(q: str) -> bool:
    low = q.lower()
    has_img_noun = any(w in low for w in ("ছবি", "পিকচার", "পিক", "chobi", "pic", "picture", "image", "photo", "wallpaper", "logo"))
    has_action = any(w in low for w in ("বানা", "আঁক", "তৈরি", "দাও", "banaw", "banao", "ako", "dao", "draw", "create", "generate", "make"))
    return (has_img_noun and has_action) or low.startswith(("draw ", "imagine ", "/img ", "ছবি বানাও", "ছবি আঁকো"))

def _call_llm_text(sys_prompt: str, user_msg: str, history: list, max_tokens: int = 160) -> str | None:
    # 1. Try Groq / xAI first (ultra-fast <1s response)
    for prov, key in (("groq", GROQ_API_KEY), ("xai", GROK_API_KEY)):
        if not key:
            continue
        base_url = "https://api.groq.com/openai/v1" if prov == "groq" else "https://api.x.ai/v1"
        preferred = (
            [
                "llama-3.3-70b-versatile",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "llama-3.1-8b-instant",
            ]
            if prov == "groq"
            else ["grok-3-mini", "grok-3-latest", "grok-2-latest"]
        )
        models = _pick_best_models(base_url, key, preferred)
        messages = [{"role": "system", "content": sys_prompt}]
        for item in history[-6:]:
            role = "assistant" if item.get("role") == "assistant" else "user"
            txt = (item.get("content") or "").strip()
            if txt:
                messages.append({"role": role, "content": txt})
        if messages[-1]["content"] != user_msg:
            messages.append({"role": "user", "content": user_msg})

        for model in models[:2]:
            try:
                r = HTTP_SESSION.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": 0.4,
                        "frequency_penalty": 0.4,
                        "max_tokens": max_tokens,
                    },
                    timeout=10,
                )
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"].strip()
                print(f"AI_ERR: {prov}/{model} -> {r.status_code}: {r.text[:150]}", flush=True)
            except Exception as ex:
                print(f"AI_EXC: {prov}/{model} -> {repr(ex)}", flush=True)

    # 2. Fallback to Gemini (if GEMINI_API_KEY is set)
    if GEMINI_API_KEY:
        contents = []
        for item in history[-6:]:
            role = "model" if item.get("role") == "assistant" else "user"
            txt = (item.get("content") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})
        if not contents or contents[-1]["parts"][0]["text"] != user_msg:
            contents.append({"role": "user", "parts": [{"text": user_msg}]})

        for g_model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.8-flash"]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent?key={GEMINI_API_KEY}"
            payload = {
                "system_instruction": {"parts": [{"text": sys_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": max_tokens},
            }
            try:
                r = HTTP_SESSION.post(url, json=payload, timeout=10)
                if r.status_code == 200:
                    cands = r.json().get("candidates") or []
                    if cands and cands[0].get("content", {}).get("parts"):
                        reply = "".join(p.get("text", "") for p in cands[0]["content"]["parts"]).strip()
                        if reply:
                            return reply
                print(f"AI_ERR: gemini/{g_model} -> {r.status_code}: {r.text[:150]}", flush=True)
            except Exception as ex:
                print(f"AI_EXC: gemini/{g_model} -> {repr(ex)}", flush=True)

    return None

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    history = data.get("history") or []
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    if not (GEMINI_API_KEY or GROQ_API_KEY or GROK_API_KEY):
        return jsonify({"reply": f"আমি কাইরো ({CREATOR_NAME}, {CREATOR_LOCATION})।"})

    try:
        if _is_image_request(user_msg):
            img_sys = (
                "Convert the user's image request (in Bengali, Banglish, or English) into a short, vivid, "
                "high-quality English image generation prompt (15 to 25 words max). Output ONLY the English prompt, nothing else."
            )
            eng_prompt = _call_llm_text(img_sys, user_msg, [], max_tokens=70) or user_msg
            eng_prompt = re.sub(r'["\n]+', " ", eng_prompt).strip()[:240]
            seed = random.randint(1, 999999)
            image_url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(eng_prompt)}?width=768&height=768&nologo=true&seed={seed}"
            has_en = bool(re.match(r"^[A-Za-z0-9\s.,!?'-]+$", user_msg)) and not any(
                b in user_msg.lower() for b in ("chobi", "banaw", "banao", "ako", "dao")
            )
            reply_txt = "Here is the image I created for you." if has_en else "এই যে, আপনার জন্য ছবিটি তৈরি করেছি।"
            return jsonify({"reply": reply_txt, "image_url": image_url})

        live_context = _fetch_live_context(user_msg)
        sys_prompt = _build_system_prompt(live_context)
        reply = _call_llm_text(sys_prompt, user_msg, history, max_tokens=160)
        if reply:
            return jsonify({"reply": reply})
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

    # 1. Fish Audio S3 Pro Free with live chunk streaming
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
                timeout=20,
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
                timeout=15,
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
