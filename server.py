import os, io, wave, base64, asyncio, requests
import edge_tts
import miniaudio
from flask import Flask, request, Response

app = Flask(__name__)
API_KEY = os.environ["GEMINI_API_KEY"]
BASE = "https://generativelanguage.googleapis.com/v1beta/models"
VOICE = "bn-BD-NabanitaNeural"

@app.route("/health")
def health():
    return "OK"

async def tts_mp3(text):
    communicate = edge_tts.Communicate(text, VOICE)
    mp3 = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3 += chunk["data"]
    return mp3

@app.route("/talk", methods=["POST"])
def talk():
    pcm = request.data
    print("Audio paisi:", len(pcm), flush=True)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(pcm)
    wav_b64 = base64.b64encode(buf.getvalue()).decode()

    r = requests.post(
        f"{BASE}/gemini-3.6-flash:generateContent?key={API_KEY}",
        json={
            "contents": [{"parts": [
                {"text": "User Bangla te kotha bolse. Sudhu choto kore Bangla te reply dao, 1-2 line e. Onno kichu likhba na."},
                {"inline_data": {"mime_type": "audio/wav", "data": wav_b64}}
            ]}],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": "minimal"},
                "maxOutputTokens": 100
            }
        }, timeout=60)
    print("Gemini:", r.status_code, flush=True)
    if r.status_code != 200:
        print(r.text, flush=True)
        return Response(b"", status=502)
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    print("Reply len:", len(text), flush=True)

    mp3 = asyncio.run(tts_mp3(text))
    decoded = miniaudio.decode(
        mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000)
    audio = bytes(decoded.samples)
    print("Audio pathaitesi:", len(audio), flush=True)
    return Response(audio, mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
