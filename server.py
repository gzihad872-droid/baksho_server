import os, io, wave, asyncio, base64, time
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
    "Tumi BAKSHO, ekta Bangla voice assistant. "
    "Audio te user ekta proshno ba kotha bolbe. "
    "User ja bolse ta kokhono repeat korba na, tar uttor diba. "
    "Jemon user bolle 'kemon aso', tumi bolba 'Ami valo asi, tumi kemon aso?' "
    "User bolle 'tumar nam ki', tumi bolba 'Amar nam BAKSHO.' "
    "Uttor Bangla te, 1-2 line, shudhu uttor tai likhba. "
    "Kotha osposhto hoileo chesta kore bujhe uttor dao, "
    "ekdom na bujhle bolo: Abar ektu clear kore bolo to. "
    "Shudhu jodi kono manush er awaj ei na thake, khali background noise thake, "
    "taile shudhu NO_SPEECH likhba."
)

def clean_audio(pcm, rate):
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(a) == 0:
        return pcm
    a -= a.mean()
    print(f"Audio stats: peak {np.abs(a).max():.0f}, avg {np.abs(a).mean():.0f}", flush=True)
    loud = np.where(np.abs(a) > 800)[0]
    if len(loud):
        pad = rate // 5
        a = a[max(0, loud[0] - pad):min(len(a), loud[-1] + pad)]
    peak = np.abs(a).max()
    if peak > 0:
        a = a * (28000 / peak)
    return np.clip(a, -32768, 32767).astype(np.int16).tobytes()

def pcm_to_wav(pcm, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()

def ask_gemini(pcm, rate):
    wav_b64 = base64.b64encode(pcm_to_wav(clean_audio(pcm, rate), rate)).decode()
    body = {"contents": [{"parts": [
        {"text": PROMPT},
        {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
    ]}]}
    for model in MODELS:
        try:
            t0 = time.time()
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": API_KEY}, json=body, timeout=15)
            print(f"Gemini {model}: {r.status_code}, {time.time()-t0:.1f}s", flush=True)
            if r.status_code == 200:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                print("Reply:", text, flush=True)
                return text
            print(r.text[:200], flush=True)
        except Exception as e:
            print(f"Gemini {model} error: {e}", flush=True)
    return "Dukkho, Gemini ekhon basto. Abar bolo."

async def tts_mp3(text):
    comm = edge_tts.Communicate(text, "bn-BD-NabanitaNeural", rate="+10%")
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
    rate = int(request.headers.get("X-Rate", 8000))
    print(f"Audio: {len(pcm)} byte, rate {rate}", flush=True)
    text = ask_gemini(pcm, rate)
    if "NO_SPEECH" in text:
        print("Kotha nai, chup thaklam", flush=True)
        return Response(b"\x00\x00" * 2400, mimetype="application/octet-stream")
    return Response(text_to_pcm(text), mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
