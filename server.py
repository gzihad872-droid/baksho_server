import os
import io
import json
import base64
import wave
import asyncio
import numpy as np
import requests
import edge_tts
import miniaudio
from flask import Flask, request, Response

app = Flask(__name__)

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.5-flash"]
VOICE = "bn-BD-NabanitaNeural"
SPEAKER_THRESHOLD = 0.80

WAKE_WORDS = ["baksho", "bakso", "baxo", "বাক্স", "বাকশো", "বাক্সো"]

def voice_embedding(pcm_bytes, rate=16000):
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if len(audio) < rate // 2:
        return None
    frame = int(rate * 0.025)
    hop = int(rate * 0.010)
    window = np.hanning(frame)
    frames = []
    energies = []
    for start in range(0, len(audio) - frame, hop):
        seg = audio[start:start + frame]
        energies.append(np.mean(seg ** 2))
        frames.append(seg * window)
    if not frames:
        return None
    frames = np.array(frames)
    energies = np.array(energies)
    cutoff = max(np.percentile(energies, 60), 1e-5)
    voiced = frames[energies >= cutoff]
    if len(voiced) < 10:
        voiced = frames

    spectrum = np.abs(np.fft.rfft(voiced, n=512, axis=1)) ** 2
    freqs = np.fft.rfftfreq(512, 1.0 / rate)

    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700.0)

    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595.0) - 1)

    mel_points = np.linspace(hz_to_mel(80), hz_to_mel(7600), 26)
    hz_points = mel_to_hz(mel_points)
    filters = np.zeros((24, len(freqs)))
    for i in range(24):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        for j, f in enumerate(freqs):
            if left <= f <= center:
                filters[i, j] = (f - left) / max(center - left, 1)
            elif center < f <= right:
                filters[i, j] = (right - f) / max(right - center, 1)

    mel_energy = np.dot(spectrum, filters.T)
    log_mel = np.log(mel_energy + 1e-6)
    emb = np.concatenate([log_mel.mean(axis=0), log_mel.std(axis=0)])
    emb = emb - emb.mean()
    norm = np.linalg.norm(emb)
    if norm == 0:
        return None
    return emb / norm

def speaker_check(pcm_bytes, rate, saved_csv):
    if not saved_csv:
        return "unknown", 0.0
    try:
        saved = np.array([float(x) for x in saved_csv.split(",")], dtype=np.float32)
    except ValueError:
        return "unknown", 0.0
    emb = voice_embedding(pcm_bytes, rate)
    if emb is None or len(saved) != len(emb):
        return "unknown", 0.0
    saved = saved / max(np.linalg.norm(saved), 1e-9)
    score = float(np.dot(emb, saved))
    return ("vai" if score >= SPEAKER_THRESHOLD else "other"), score

def pcm_to_wav(pcm_bytes, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()

def ask_gemini(wav_bytes, awake, speaker):
    if speaker == "vai":
        who = "Kotha bolse tomar malik, take 'vai' bole dakba."
    elif speaker == "other":
        who = "Kotha bolse onno ekjon manush, vai na. Take vai bolba na, formal vabe kotha bolba."
    else:
        who = "Ke bolse jana nai."
    prompt = f"""Tumi Baksho, ekta choto Bangla voice assistant robot.
{who}
Uporer audio ta mon diye shono. Audio te Bangla kotha thakteo pare, nao pare.
"heard" e shudhu ja sotti shunso tai likhba. Kichu na shunle ba shudhu shobdo hoile "heard" khali rakho.
Nije theke "Baksho" word bosaba na, audio te na thakle likhba na.
Shudhu ei JSON ta dao, ar kichu na:
{{"heard": "audio te ja bolse hubuhu Bangla te", "reply": "tomar uttor"}}
Niyom:
- Reply obosshoi Bangla horofe likhba, Roman Bangla ekdom na. Jemon: "হ্যাঁ ভাই বলো, আমি শুনতেছি"
- Reply 15 theke 22 word er moddhe, natural vabe, bondhur moto kore.
- Ja jano na ta banaiya bolba na. Weather, somoy, baire ki hoitese eigula na janle bolba jano na.
- Shudhu 'Baksho' bolle choto kore sara dao, jemon "হ্যাঁ ভাই বলো".
"""
    payload = {
        "contents": [{
            "parts": [
                {"inlineData": {
                    "mimeType": "audio/wav",
                    "data": base64.b64encode(wav_bytes).decode(),
                }},
                {"text": prompt},
            ]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "responseMimeType": "application/json",
        },
    }
    for model in MODELS:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": GEMINI_KEY},
                json=payload,
                timeout=60,
            )
            print(model, "status:", r.status_code)
            if r.status_code != 200:
                print(r.text[:500])
                continue
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            print("Gemini raw:", text[:500])
            text = text.strip().strip("`")
            if text.startswith("json"):
                text = text[4:]
            try:
                data = json.loads(text)
                return data.get("heard", ""), data.get("reply", "")
            except json.JSONDecodeError:
                return text, text
        except Exception as e:
            print(model, "error:", e)
    return "", ""

async def tts_mp3(text):
    communicate = edge_tts.Communicate(text, VOICE, rate="-8%", pitch="-3Hz")
    audio = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio

def speak_pcm(text):
    mp3 = asyncio.run(tts_mp3(text))
    decoded = miniaudio.decode(
        mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=16000,
    )
    return decoded.samples.tobytes()

@app.route("/health")
def health():
    return "ok"

@app.route("/enroll", methods=["POST"])
def enroll():
    rate = int(request.headers.get("X-Rate", 16000))
    emb = voice_embedding(request.get_data(), rate)
    if emb is None:
        return Response("voice pai nai", status=400)
    csv = ",".join(f"{x:.5f}" for x in emb)
    print("Enroll sample OK")
    return Response(csv, mimetype="text/plain")

@app.route("/talk", methods=["POST"])
def talk():
    rate = int(request.headers.get("X-Rate", 16000))
    awake = request.headers.get("X-Awake", "0") == "1"
    pcm = request.get_data()
    print(f"Audio asche: {len(pcm)} byte, awake: {awake}")

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if len(samples):
        peak = np.max(np.abs(samples))
        rms = np.sqrt(np.mean(samples ** 2))
        clip = np.mean(np.abs(samples) > 32000) * 100
        print(f"Peak: {peak:.0f} RMS: {rms:.0f} Clip: {clip:.1f}%")
        if peak > 500:
            samples = samples * (29000.0 / peak)
            pcm = samples.astype(np.int16).tobytes()

    speaker, score = speaker_check(pcm, rate, request.headers.get("X-Voice", ""))
    print(f"Speaker: {speaker} score: {score:.3f}")

    heard, reply = ask_gemini(pcm_to_wav(pcm, rate), awake, speaker)
    print("Heard:", heard)
    print("Reply:", reply)

    heard_low = heard.lower()
    wake = any(w in heard_low for w in WAKE_WORDS)
    if not awake and speaker == "other":
        wake = False
    if not awake and not wake:
        return Response(status=204, headers={
            "X-Wake": "0",
            "X-Speaker": speaker,
            "X-Voice-Score": f"{score:.3f}",
        })

    if not reply:
        reply = "ভাই বুঝতে পারি নাই, আবার বলো তো"
    pcm_reply = speak_pcm(reply)
    return Response(pcm_reply, mimetype="application/octet-stream", headers={
        "X-Wake": "1" if wake else "0",
        "X-Speaker": speaker,
        "X-Voice-Score": f"{score:.3f}",
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
