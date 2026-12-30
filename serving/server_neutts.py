#!/usr/bin/env python3
"""OpenAI-kompatibler TTS-Server für neuphonic/neutts-mini-1.
Gleiche API wie die übrigen Adapter:
  POST /v1/audio/speech   – {input, voice, language}
  GET  /v1/voices
  GET  /health

Läuft über neutts, die Laufzeit des Herstellers (C++, GGUF, nur CPU, ohne
torch). Sie schreibt Zahlen, Daten und Beträge selbst aus; gemessen wird also
das Produkt, wie es ausgeliefert wird.

Alles kommt aus dem Modellspeicher: Ein lokaler Ordner als Modellpfad lädt
nichts nach. Die Nutzungszählung des Herstellers ist abgeschaltet.

Stimmen: die eingebauten in der angefragten Sprache (sie stecken im Paket) und
jede Referenz voices/<name>.wav mit dem Transkript voices/<name>.txt, beim
Start geklont. Eine unbekannte Stimme ist ein Fehler (HTTP 400), kein stiller
Rückfall; ebenso eine eingebaute Stimme einer anderen Sprache.

Das Modell spricht höchstens 30 s je Aufruf. Zu langen Text weist die Laufzeit
ab, oder sie bricht mitten im Satz ab und warnt nur. Beides wird hier zu
HTTP 422 — ein abgeschnittener Clip sähe sonst wie ein Aussprachefehler aus.

Ohne festen Seed zieht die Laufzeit je Aufruf einen neuen und schreibt ihn ins
Log; die Wiederholungen im Rundlauf messen also echte Streuung.
"""
from __future__ import annotations

import io
import json
import logging
import os
import time
import warnings
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

log = logging.getLogger("neutts-server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_PATH = os.environ.get("NEUTTS_MODEL", "/hf_models/neuphonic--neutts-mini-1")
VOICES_DIR = Path(os.environ.get("NEUTTS_VOICES", "/voices"))
VOICES_LANG = os.environ.get("NEUTTS_VOICES_LANG", "de")  # Sprache der Referenzaufnahmen
LANG = os.environ.get("NEUTTS_LANG", "de")
DEFAULT_VOICE = os.environ.get("NEUTTS_VOICE", "jonas")   # erste deutsche Stimme des Pakets
THREADS = int(os.environ.get("NEUTTS_THREADS", "0"))      # 0: Voreinstellung der Laufzeit
ABGESCHNITTEN = "the audio stopped at the 30 s limit"     # Anfang der Warnung von neutts

app = FastAPI(title="neutts-tts", version="0.1.0")
tts = None
stimmen: dict[str, str] = {}  # Name → Sprache der Aufnahme


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1, max_length=4096)
    voice: str = ""
    language: str = "de"
    response_format: str = "wav"
    model: str | None = None
    speed: float | None = None


def klonen(modell) -> dict[str, str]:
    """Jede Referenz mit Transkript klonen; Bedenken der Laufzeit ins Log."""
    geklont = {}
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        text = wav.with_suffix(".txt")
        if not text.is_file():
            log.warning("Stimme '%s' ohne Transkript %s, übersprungen", wav.stem, text.name)
            continue
        with warnings.catch_warnings(record=True) as bedenken:
            warnings.simplefilter("always")
            modell.add_voice(wav.stem, str(wav), text.read_text(encoding="utf-8").strip(),
                             language=VOICES_LANG)
        for b in bedenken:
            log.warning("Stimme '%s': %s", wav.stem, b.message)
        geklont[wav.stem] = VOICES_LANG
    return geklont


@app.on_event("startup")
def load_model() -> None:
    global tts, stimmen
    import neutts
    from neutts import neutts_mini

    if not Path(MODEL_PATH).is_dir():  # sonst hielte neutts den Pfad für ein HF-Repo
        raise FileNotFoundError(f"Modellordner fehlt: {MODEL_PATH}")
    t0 = time.time()
    log.info("Lade NeuTTS Mini 1 aus %s (neutts %s) ...", MODEL_PATH, version("neutts"))
    modell = neutts.NeuTTSMini(MODEL_PATH, language=LANG, n_threads=THREADS,
                               neural_engine="off", watermark=False, telemetry=False)
    katalog = json.loads((Path(neutts_mini.__file__).parent / "voices" / "voices.json")
                         .read_text(encoding="utf-8"))
    alle = {name: v["language"] for name, v in katalog.items()} | klonen(modell)
    # Jede Stimme einmal sprechen: öffnet sie (sonst zahlte der erste Testfall
    # dafür) und beweist vor /health = ok, dass die Synthese läuft.
    for name in [n for n, sprache in alle.items() if sprache == LANG]:
        modell.infer("Guten Morgen.", speaker=name, language=LANG)
    warnings.filterwarnings("error", message=ABGESCHNITTEN)
    tts, stimmen = modell, alle
    log.info("Geladen in %.1fs (sr=%d, %s, Stimmen für %s: %s)", time.time() - t0,
             tts.sample_rate, tts.compute, LANG, voices()["voices"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if tts is not None else "loading", "model": MODEL_PATH,
            "laufzeit": f"neutts {version('neutts')}", "lang": LANG}


@app.get("/v1/voices")
def voices() -> dict:
    return {"voices": [n for n, sprache in stimmen.items() if sprache == LANG], "languages": [LANG]}


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest) -> Response:
    if tts is None:
        raise HTTPException(503, "Modell lädt noch")
    if req.response_format != "wav":
        raise HTTPException(400, f"Nur 'wav' unterstützt, nicht '{req.response_format}'")
    sprache = req.language.split("-")[0].lower()
    stimme = req.voice or DEFAULT_VOICE
    if stimmen.get(stimme) != sprache:
        passend = [n for n, s in stimmen.items() if s == sprache]
        raise HTTPException(400, f"Keine Stimme '{stimme}' für '{req.language}'; vorhanden: {passend}")
    t0 = time.time()
    try:
        audio = tts.infer(req.input, speaker=stimme, language=req.language)
    except UserWarning as e:
        raise HTTPException(422, f"Audio abgeschnitten: {e}") from e
    except ValueError as e:
        raise HTTPException(422, f"Text abgelehnt: {e}") from e
    wall = time.time() - t0
    pcm = np.clip(audio, -1.0, 1.0)
    duration = len(pcm) / tts.sample_rate
    log.info("synthesize: %d Zeichen -> %.2fs Audio in %.2fs (RTF %.3f, voice=%s, lang=%s)",
             len(req.input), duration, wall, wall / max(duration, 1e-6), stimme, req.language)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes((pcm * 32767).astype(np.int16).tobytes())
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"X-Audio-Duration": f"{duration:.3f}", "X-Synthesis-Time": f"{wall:.3f}"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8022")))
