import os, io, wave, asyncio, base64
import requests
import edge_tts
import miniaudio
import numpy as np
from flask import Flask, request, Response

app = Flask(__name__)
API_KEY = os.environ.get("GEMINI_API_KEY", "")

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-3.6-flash",
]

PROMPT = (
    "Tumi BAKSHO, ekta Bangla voice assistant. "
    "Audio te ja bola hoise mon diye shune Bangla te choto kore uttor dao, "
    "2-3 line er beshi na. Shudhu uttor tai likhba, ar kichu na."
)

def clean_audio(pcm):
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(a) == 0:
        return pcm
    a -= a.mean()
    # chupchap ongsho kata
    loud = np.where(np.abs(a) > 800)[0]
    if len(loud):
        s = max(0, loud[0] - 1600)
        e = min(len(a), loud[-1] + 1600)
        a = a[s:e]
    # awaj jore kora
    peak = np.abs(a).max()
    if peak > 0:
        a = a * (28000 / peak)
    return np.clip(a, -32768, 32767).astype(np.int16).tobytes()

def pcm_to_wav(pcm, rate=8000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()

def ask_gemini(pcm):
    wav_b64 = base64.b64encode(pcm_to_wav(clean_audio(pcm))).decode()
    body = {"contents": [{"parts": [
        {"text": PROMPT},
        {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
    ]}]}
    for model in MODELS:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": API_KEY}, json=body, timeout=15)
            print(f"Gemini {model}: {r.status_code}", flush=True)
            if r.status_code == 200:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                print("Reply:", text, flush=True)
                return text
        except Exception as e:
            print(f"Gemini {model} error: {e}", flush=True)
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
    decoded = miniaudio.decode(mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1, sample_rate=24000)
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
