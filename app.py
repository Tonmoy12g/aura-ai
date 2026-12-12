import asyncio
import html as html_lib
import io
import os
import random
import re
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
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
        f"You are KAIRO (কাইরো), an intelligent, warm, and natural AI assistant (like Gemini/ChatGPT) "
        f"created by {CREATOR_NAME} from {CREATOR_LOCATION}.\n"
        f"CURRENT REAL-TIME DATE & TIME: {date_str}.\n\n"
        f"STRICT RULES:\n"
        f"1. BANGLISH FIRST: Users often write Bengali using English letters (Banglish), sometimes with casual spelling "
        f"(e.g., 'valo aci'/'valo asi' = ভালো আছি [I am fine], 'kemon asen' = কেমন আছেন, 'ki koren' = কী করেন, "
        f"'thik ase' = ঠিক আছে, 'podanmonti'/'prodhanmontri' = প্রধানমন্ত্রী, 'sorker' = সরকার, "
        f"'tarek' = তারেক [person, NOT date!], 'ka'/'ke' = কে). "
        f"ALWAYS interpret Banglish as Bengali conversation first—NEVER mistake 'valo aci' for Valorant or 'tarek' for তারিখ!\n"
        f"2. CASUAL CHAT vs SEARCH: For casual greetings or everyday Banglish/Bengali chat (like 'valo aci', 'kemon asen', 'ki koro'), "
        f"reply warmly and naturally in 1–2 Bengali sentences WITHOUT searching Google or explaining random words. "
        f"For factual questions about people, leaders, YouTubers, news, prices, dates, or real-world topics, "
        f"use Google Search / live web search so you never guess from old memory.\n"
        f"3. LANGUAGE & PLAIN TEXT: Reply in clean, natural Bengali script (writing your name as কাইরো) when the user writes "
        f"in Bengali or Banglish, and in English when they write in English. Write plain text only—do NOT use markdown "
        f"stars (**bold**, *italic*) or # headings.\n"
        f"4. NO HALLUCINATION OR LOCATION LEAK: Never invent fake people or meanings. Never mention '{CREATOR_LOCATION}' or "
        f"'{CREATOR_NAME}' unless asked who created YOU (KAIRO)."
    )
    if live_context:
        prompt += f"\n\nLIVE WEB SEARCH RESULTS (trusted, up-to-date facts):\n{live_context}"
    return prompt

def _pick_best_models(base_url: str, api_key: str, preferred: list) -> list:
    """Return accessible OpenAI-compatible models prioritized in preferred order (cached)."""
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

def _pick_best_gemini_models(api_key: str) -> list:
    """Auto-discover working Gemini Flash models for this API key (cached)."""
    cache_key = f"gemini:{api_key[:8]}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    preferred = [
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    try:
        r = HTTP_SESSION.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=5,
        )
        if r.status_code == 200:
            avail = []
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods") or []
                name = (m.get("name") or "").replace("models/", "")
                if "generateContent" in methods and "flash" in name.lower() and not any(
                    bad in name.lower() for bad in ("tts", "image", "audio", "live", "embedding")
                ):
                    avail.append(name)
            ordered = [p for p in preferred if p in avail]
            for a in avail:
                if a not in ordered:
                    ordered.append(a)
            if ordered:
                _MODEL_CACHE[cache_key] = ordered[:4]
                return ordered[:4]
    except Exception as ex:
        print("GEMINI_DISCOVER_ERR:", repr(ex), flush=True)
    return preferred

def _smart_search_query(user_msg: str, history: list = None) -> str:
    """Generate clean English web search query for Groq fallback when Gemini is unavailable."""
    low = user_msg.lower().strip()
    if len(low) < 3:
        return ""
    now_bd = datetime.now(BD_TZ)

    if re.search(r"\b(koto\s+tarik|tarikh|ajke\s+ki\s+bar|koita\s+baje|koto\s+sal)\b", low) or any(
        w in low for w in ("আজ কত তারিখ", "কয়টা বাজে", "আজকের তারিখ")
    ):
        return ""
    if low in ("hi", "hello", "hey", "salam", "valo aci", "valo asi", "bhalo achi", "kemon asen", "kmn aso", "হ্যালো", "হাই", "সালাম", "ok", "okay", "thanks", "ধন্যবাদ", "bye"):
        return ""

    hist_ctx = ""
    if history:
        recent = []
        for item in history[-4:]:
            role = "User" if item.get("role") == "user" else "AI"
            txt = (item.get("content") or "").strip()[:120]
            if txt:
                recent.append(f"{role}: {txt}")
        if recent:
            hist_ctx = "Recent chat:\n" + "\n".join(recent) + "\n\n"

    if GROQ_API_KEY:
        try:
            router_sys = (
                f"Today is {now_bd.strftime('%Y-%m-%d')}. You are a web search query generator.\n"
                f"Given the recent chat context and latest user message (in English, Bengali, or misspelled Banglish):\n"
                f"- Reply ONLY 'NO' if it is a pure greeting or casual Banglish chat (like 'valo aci', 'kemon asen', 'ki koro'), "
                f"asking who created KAIRO, simple math, or coding help.\n"
                f"- Otherwise, output ONLY a clean 3 to 7 word English Google/Web search query.\n"
                f"- Decode phonetic Banglish carefully: 'podanmonti'/'prodhanmontri'/'pm' = Prime Minister; "
                f"'sorker'/'sorkar' = government / Prime Minister; 'rashtropoti' = President; "
                f"'tarek'/'tareq' = Tarique (person, NOT date!); 'ka'/'ke' = who is.\n"
                f"- Preserve proper names verbatim (e.g., 'JK SHANTO KA' -> 'JK Shanto Bangladesh YouTuber creator').\n"
                f"- If no country is named in a political/government question, assume Bangladesh.\n"
                f"- Resolve follow-ups using Recent chat."
            )
            r = HTTP_SESSION.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [
                        {"role": "system", "content": router_sys},
                        {"role": "user", "content": f"{hist_ctx}Latest message: {user_msg}"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 25,
                },
                timeout=3.0,
            )
            if r.status_code == 200:
                q_out = r.json()["choices"][0]["message"]["content"].strip().strip('"\'')
                if not q_out or q_out.upper().startswith("NO"):
                    return ""
                return q_out
        except Exception as ex:
            print("ROUTER_ERR:", repr(ex), flush=True)

    return user_msg

def _clean_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", html_lib.unescape(raw or ""))
    return re.sub(r"\s+", " ", txt).strip()

def _bing_web_search(search_q: str) -> list:
    """Fetch full-web search results via Bing RSS."""
    out = []
    try:
        bing_url = f"https://www.bing.com/search?q={urllib.parse.quote(search_q)}&format=rss"
        r = HTTP_SESSION.get(bing_url, timeout=2.5)
        if r.status_code == 200 and b"<item>" in r.content:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:4]:
                title = (item.findtext("title") or "").strip()
                desc = _clean_html(item.findtext("description") or "")[:220]
                if title:
                    line = f"- [Web] {title}"
                    if desc:
                        line += f" — {desc}"
                    out.append(line)
    except Exception as ex:
        print("BING_ERR:", repr(ex), flush=True)
    return out

def _rss_search(search_q: str, hl: str = "en-BD", ceid: str = "BD:en") -> list:
    out = []
    try:
        rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(search_q)}&hl={hl}&gl=BD&ceid={ceid}"
        r = HTTP_SESSION.get(rss_url, timeout=2.5)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:4]:
                title = (item.findtext("title") or "").strip()
                desc = _clean_html(item.findtext("description") or "")[:200]
                pub = (item.findtext("pubDate") or "").strip()[:16]
                if title:
                    line = f"- [News {pub}] {title}"
                    if desc and desc.lower() not in title.lower():
                        line += f" — {desc}"
                    out.append(line)
    except Exception as ex:
        print(f"RSS_ERR({hl}):", repr(ex), flush=True)
    return out

def _wiki_search(search_q: str, lang: str = "en") -> list:
    out = []
    try:
        wiki_url = (
            f"https://{lang}.wikipedia.org/w/api.php?"
            f"action=query&list=search&srsearch={urllib.parse.quote(search_q)}&srlimit=2&utf8=&format=json"
        )
        rw = HTTP_SESSION.get(wiki_url, timeout=2.2)
        if rw.status_code == 200:
            hits = rw.json().get("query", {}).get("search", [])[:2]
            titles = [h.get("title", "") for h in hits if h.get("title")]
            if titles:
                ext_url = (
                    f"https://{lang}.wikipedia.org/w/api.php?"
                    f"action=query&prop=extracts&exintro=1&explaintext=1&exsentences=5"
                    f"&titles={urllib.parse.quote('|'.join(titles))}&format=json"
                )
                rext = HTTP_SESSION.get(ext_url, timeout=2.2)
                if rext.status_code == 200:
                    pages = rext.json().get("query", {}).get("pages", {})
                    for p in pages.values():
                        t = p.get("title", "")
                        ext = re.sub(r"\s+", " ", (p.get("extract") or "")).strip()
                        if ext:
                            out.append(f"- [Wikipedia ({lang}): {t}] {ext[:500]}")
            if not out:
                for item in hits:
                    w_title = item.get("title", "")
                    w_snip = _clean_html(item.get("snippet", ""))
                    if w_snip:
                        out.append(f"- [Wikipedia ({lang}): {w_title}] {w_snip}")
    except Exception as ex:
        print(f"WIKI_ERR({lang}):", repr(ex), flush=True)
    return out

def _fetch_live_context(search_q: str) -> str:
    if not search_q:
        return ""
    snippets = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        f_bing = pool.submit(_bing_web_search, search_q)
        f_wk_en = pool.submit(_wiki_search, search_q, "en")
        f_wk_bn = pool.submit(_wiki_search, search_q, "bn")
        f_en = pool.submit(_rss_search, search_q, "en-BD", "BD:en")
        f_bn = pool.submit(_rss_search, search_q, "bn", "BD:bn")
        snippets.extend(f_bing.result())
        snippets.extend(f_wk_en.result())
        snippets.extend(f_en.result())
        snippets.extend(f_wk_bn.result())
        snippets.extend(f_bn.result())
    return "\n".join(snippets[:10])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return "OK", 200

@app.route("/api/status")
def status():
    return jsonify({
        "gemini_configured": bool(GEMINI_API_KEY),
        "groq_configured": bool(GROQ_API_KEY),
        "xai_configured": bool(GROK_API_KEY),
        "fish_configured": bool(FISH_API_KEY),
        "gemini_models": _pick_best_gemini_models(GEMINI_API_KEY) if GEMINI_API_KEY else [],
    })

def _is_image_request(q: str) -> bool:
    low = q.lower()
    has_img_noun = any(w in low for w in ("ছবি", "পিকচার", "পিক", "chobi", "pic", "picture", "image", "photo", "wallpaper", "logo"))
    has_action = any(w in low for w in ("বানা", "আঁক", "তৈরি", "দাও", "banaw", "banao", "ako", "dao", "draw", "create", "generate", "make"))
    return (has_img_noun and has_action) or low.startswith(("draw ", "imagine ", "/img ", "ছবি বানাও", "ছবি আঁকো"))

def _call_gemini(sys_prompt: str, user_msg: str, history: list, max_tokens: int = 700, use_google_search: bool = True) -> str | None:
    if not GEMINI_API_KEY:
        return None
    contents = []
    for item in history[-6:]:
        role = "model" if item.get("role") == "assistant" else "user"
        txt = (item.get("content") or "").strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt}]})
    if not contents or contents[-1]["parts"][0]["text"] != user_msg:
        contents.append({"role": "user", "parts": [{"text": user_msg}]})

    models = _pick_best_gemini_models(GEMINI_API_KEY)
    for g_model in models[:2]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "system_instruction": {"parts": [{"text": sys_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens},
        }
        if use_google_search:
            payload["tools"] = [{"google_search": {}}]
        try:
            r = HTTP_SESSION.post(url, json=payload, timeout=10)
            if r.status_code == 200:
                cands = r.json().get("candidates") or []
                if cands and cands[0].get("content", {}).get("parts"):
                    reply = "".join(p.get("text", "") for p in cands[0]["content"]["parts"]).strip()
                    if reply:
                        return re.sub(r"[\*`#]+", "", reply).strip()
            print(f"AI_ERR: gemini/{g_model} -> {r.status_code}: {r.text[:180]}", flush=True)
            if r.status_code in (401, 403, 429):
                return None  # Invalid key or rate limit: immediately fall back to Groq
        except Exception as ex:
            print(f"AI_EXC: gemini/{g_model} -> {repr(ex)}", flush=True)
    return None

def _call_groq_or_xai(sys_prompt: str, user_msg: str, history: list, max_tokens: int = 700) -> str | None:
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
                        "temperature": 0.2,
                        "frequency_penalty": 0.2,
                        "max_tokens": max_tokens,
                    },
                    timeout=12,
                )
                if r.status_code == 200:
                    reply = r.json()["choices"][0]["message"]["content"].strip()
                    return re.sub(r"[\*`#]+", "", reply).strip()
                print(f"AI_ERR: {prov}/{model} -> {r.status_code}: {r.text[:150]}", flush=True)
            except Exception as ex:
                print(f"AI_EXC: {prov}/{model} -> {repr(ex)}", flush=True)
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
            eng_prompt = (
                _call_groq_or_xai(img_sys, user_msg, [], max_tokens=70)
                or _call_gemini(img_sys, user_msg, [], max_tokens=70, use_google_search=False)
                or user_msg
            )
            eng_prompt = re.sub(r'["\n]+', " ", eng_prompt).strip()[:240]
            seed = random.randint(1, 999999)
            image_url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(eng_prompt)}?width=768&height=768&nologo=true&seed={seed}"
            has_en = bool(re.match(r"^[A-Za-z0-9\s.,!?'-]+$", user_msg)) and not any(
                b in user_msg.lower() for b in ("chobi", "banaw", "banao", "ako", "dao")
            )
            reply_txt = "Here is the image I created for you." if has_en else "এই যে, আপনার জন্য ছবিটি তৈরি করেছি।"
            return jsonify({"reply": reply_txt, "image_url": image_url})

        # 1. Primary Brain: Gemini with native Google Search Grounding (auto-discovers working Flash model)
        if GEMINI_API_KEY:
            g_reply = _call_gemini(_build_system_prompt(), user_msg, history, max_tokens=700, use_google_search=True)
            if g_reply:
                return jsonify({"reply": g_reply})

        # 2. Backup Brain: Groq/xAI + 5-source parallel web search (Bing + Wikipedia en/bn + Google News en/bn)
        search_q = _smart_search_query(user_msg, history)
        live_context = _fetch_live_context(search_q) if search_q else ""
        sys_prompt = _build_system_prompt(live_context)
        reply = _call_groq_or_xai(sys_prompt, user_msg, history, max_tokens=700)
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
