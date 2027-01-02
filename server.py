import os, io, wave, asyncio, base64, time, re
import requests
import edge_tts
import miniaudio
import numpy as np
from flask import Flask, request, Response

app = Flask(__name__)
API_KEY = os.environ.get("GEMINI_API_KEY", "")

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

PROMPT = (
    "তুমি একটা বাংলা ভয়েস অ্যাসিস্ট্যান্ট, নাম বাকশো। "
    "অডিওতে যা স্পষ্ট শোনা যায় শুধু তাই লেখো। "
    "যা শোনোনি তা কখনো বানাবে না। আবহাওয়া, বৃষ্টি, খবর এসব নিজে থেকে বলবে না, "
    "শুধু জিজ্ঞেস করলেই বলবে। "
    "কথা বুঝতে না পারলে শুনলাম লাইনে যা শুনেছ তাই লিখে, "
    "উত্তরে বলো: ঠিক বুঝলাম না, আবার বলো তো। "
    "শুধু মানুষের গলার কোনো শব্দই না থাকলে শুনলাম লাইনে লেখো: নেই। "
    "ব্যবহারকারী 'বাকশো' বলে ডাকতে পারে। স্পষ্ট শুনলে শুনলাম লাইনে 'বাকশো' লিখবে, না শুনলে কখনো লিখবে না। "
    "শুরুতে বাকশো থাকলে সেটা বাদ দিয়ে বাকি কথার উত্তর দাও। "
    "কেউ 'কি করো' বললে নিজের কথা বলবে, যেমন বসে আছি, তোমার কথা শুনছি। "
    "উত্তর হবে বাংলায় ২-৩টা বাক্য, মোট ১৫ থেকে ২২টা শব্দ, বন্ধুর মতো সহজ ভাষায়। "
    "ঠিক এই format এ লেখো:\n"
    "শুনলাম: <যা শুনেছ>\n"
    "উত্তর: <উত্তর>"
)

WAKE = ("বাক্স", "বাকশ", "বাকস", "বক্স", "বকশ", "বাস্ক", "বাশক",
        "পাকশ", "পাকস", "baksho", "bakso", "box")

def check_wake(heard):
    clean = heard.lower().replace("\u200c", "").replace("\u200d", "")
    words = re.findall(r"[\w\u0980-\u09FF]+", clean)
    for i, word in enumerate(words[:3]):
        if word.startswith(WAKE):
            return True, len(words) == i + 1
    return False, False

def clean_audio(pcm, rate):
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(a) == 0:
        return pcm
    a -= a.mean()
    print(f"Audio stats: peak {np.abs(a).max():.0f}, avg {np.abs(a).mean():.0f}", flush=True)

    frame = rate // 50
    n = len(a) // frame
    if n > 5:
        rms = np.sqrt(np.mean(a[:n*frame].reshape(n, frame) ** 2, axis=1))
        loud = np.where(rms > max(150, rms.max() * 0.06))[0]
        if len(loud):
            start = max(0, loud[0] - 15) * frame
            end = min(len(a), (loud[-1] + 15) * frame)
            a = a[start:end]
            print(f"Trim: {len(a)/rate:.1f}s rakha hoilo", flush=True)

    peak = np.abs(a).max()
    if peak > 500:
        a = a * (24000 / peak)
    return np.clip(a, -32768, 32767).astype(np.int16).tobytes()

def pcm_to_wav(pcm, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()

def ask_gemini(pcm, rate):
    wav_b64 = base64.b64encode(pcm_to_wav(clean_audio(pcm, rate), rate)).decode()
    body = {
        "contents": [{"parts": [
            {"text": PROMPT},
            {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
        ]}],
        "generationConfig": {"temperature": 0},
    }
    for model in MODELS:
        try:
            t0 = time.time()
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": API_KEY}, json=body, timeout=20)
            print(f"Gemini {model}: {r.status_code}, {time.time()-t0:.1f}s", flush=True)
            if r.status_code == 200:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                print("Gemini likhse:", text, flush=True)
                heard, answer = "", ""
                if "উত্তর:" in text:
                    before, answer = text.split("উত্তর:", 1)
                    answer = " ".join(answer.split())
                    if "শুনলাম:" in before:
                        heard = before.split("শুনলাম:", 1)[1].strip()
                else:
                    heard = text
                return heard, answer or "আবার একটু পরিষ্কার করে বলো তো, ঠিক বুঝতে পারিনি।"
            print(r.text[:200], flush=True)
        except Exception as e:
            print(f"Gemini {model} error: {e}", flush=True)
    return None, "দুঃখিত, এখন একটু ব্যস্ত আছি। আরেকবার বলো তো শুনি।"

async def tts_mp3(text):
    comm = edge_tts.Communicate(text, "bn-BD-NabanitaNeural", rate="+5%")
    out = b""
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            out += chunk["data"]
    return out

def text_to_pcm(text):
    mp3 = asyncio.run(tts_mp3(text))
    decoded = miniaudio.decode(mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1, sample_rate=16000)
    return decoded.samples.tobytes()

@app.route("/health")
def health():
    return "OK"

@app.route("/talk", methods=["POST"])
def talk():
    pcm = request.get_data()
    rate = int(request.headers.get("X-Rate", 16000))
    awake = request.headers.get("X-Awake", "1") == "1"
    print(f"Audio: {len(pcm)} byte, rate {rate}, awake {awake}", flush=True)
    heard, text = ask_gemini(pcm, rate)
    print("Shunse:", heard, flush=True)

    if heard is None:
        silent = not awake
    else:
        noise = heard in ("", "নেই", "নেই।") or heard.startswith(("[", "*", "("))
        called, only_name = check_wake(heard)
        silent = noise or (not awake and not called)
        if only_name and not awake:
            text = "হুম, বলো। শুনছি আমি।"

    if silent:
        print("Chup thaklam", flush=True)
        resp = Response("", status=204)
        resp.headers["X-Wake"] = "0"
        return resp

    print("Reply bajbe:", text, flush=True)
    resp = Response(text_to_pcm(text), mimetype="application/octet-stream")
    resp.headers["X-Wake"] = "1"
    return resp

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
