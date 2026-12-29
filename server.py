import os, io, wave, asyncio, time
import requests
import edge_tts
import miniaudio
from flask import Flask, request, Response

app = Flask(__name__)
API_KEY = os.environ.get("GEMINI_API_KEY", "")

MODELS = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

PROMPT = (
    "Tumi BAKSHO, ekta Bangla voice assistant. "
    "Audio te ja bola hoise shune Bangla te choto kore uttor dao, "
    "2-3 line er beshi na. Shudhu uttor tai likhba, ar kichu na."
)

def pcm_to_wav(pcm, rate=8000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()

def ask_gemini(pcm):
    import base64
    wav_b64 = base64.b64encode(pcm_to_wav(pcm)).decode()
    body = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
            ]
        }]
    }
    for model in MODELS:
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": API_KEY},
                    json=body,
                    timeout=25,
                )
                print(f"Gemini {model} try{attempt}: {r.status_code}", flush=True)
                if r.status_code == 200:
                    data = r.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    print("Reply:", text, flush=True)
                    return text
                if r.status_code == 503:
                    time.sleep(2)
                    continue
                break
            except Exception as e:
                print(f"Gemini {model} error: {e}", flush=True)
                break
    return "Dukkho, Gemini ekhon khub basto ase. Ektu pore abar bolo."

async def tts_mp3(text):
    comm = edge_tts.Communicate(text, "bn-BD-NabanitaNeural")
    out = b""
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            out += chunk["data"]
    return out

def text_to_pcm(text):
    mp3 = asyncio.run(tts_mp3(text))
    decoded = miniaudio.decode(
        mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000,
    )
    return decoded.samples.tobytes()

@app.route("/health")
def health():
    return "OK"

@app.route("/talk", methods=["POST"])
def talk():
    pcm = request.get_data()
    print(f"Audio paisi: {len(pcm)} byte", flush=True)
    text = ask_gemini(pcm)
    audio = text_to_pcm(text)
    print(f"TTS pathailam: {len(audio)} byte", flush=True)
    return Response(audio, mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
