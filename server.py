import os, io, wave, base64, asyncio
import requests
import edge_tts
import miniaudio
from flask import Flask, request, Response

app = Flask(__name__)
API_KEY = os.environ.get("GEMINI_API_KEY", "")
BASE = "https://generativelanguage.googleapis.com/v1beta/models"
MODELS = ["gemini-3.5-flash", "gemini-3.6-flash"]

@app.route("/health")
def health():
    return "OK"

def pcm_to_wav_b64(pcm, rate=8000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode()

def ask_gemini(pcm):
    b64 = pcm_to_wav_b64(pcm)
    payload = {
        "contents": [{
            "parts": [
                {"text": "Tumi ekta choto Bangla voice assistant, nam Baksho. "
                         "User er kotha shune Bangla te choto kore 1-2 line e reply dao. "
                         "Sudhu Bangla script e likhba, onno kichu na."},
                {"inline_data": {"mime_type": "audio/wav", "data": b64}}
            ]
        }]
    }
    for model in MODELS:
        try:
            r = requests.post(
                f"{BASE}/{model}:generateContent?key={API_KEY}",
                json=payload, timeout=25)
            print(f"Gemini {model}: {r.status_code}", flush=True)
            if r.status_code == 200:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                print("Reply:", text, flush=True)
                return text.strip()
            print(r.text[:300], flush=True)
        except Exception as e:
            print(f"Gemini {model} fail:", e, flush=True)
    return None

async def tts_mp3(text):
    communicate = edge_tts.Communicate(text, "bn-BD-NabanitaNeural")
    mp3 = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3 += chunk["data"]
    return mp3

def speak(text):
    mp3 = asyncio.run(tts_mp3(text))
    decoded = miniaudio.decode(
        mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000)
    return decoded.samples.tobytes()

@app.route("/talk", methods=["POST"])
def talk():
    pcm = request.get_data()
    print(f"Audio paisi: {len(pcm)}", flush=True)
    text = ask_gemini(pcm)
    if not text:
        text = "ভাইয়া, জেমিনি এখন ব্যস্ত আছে, একটু পরে আবার বলো।"
    try:
        audio = speak(text)
    except Exception as e:
        print("TTS fail:", e, flush=True)
        return "", 502
    print(f"Audio pathaitesi: {len(audio)}", flush=True)
    return Response(audio, mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
