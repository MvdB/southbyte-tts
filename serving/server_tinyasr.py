#!/usr/bin/env python3
"""OpenAI-kompatibler ASR-Server für TelegramMessenger/TinyASR (CPU, INT4).

  POST /v1/audio/transcriptions – multipart file, language, response_format
  GET  /v1/models
  GET  /health

Ruft die Rust-Bibliothek des Herstellers über ihre C-Schnittstelle auf
(include/tinyasr.h, Version 10) und benutzt den Weg für fertige Aufnahmen
(tinyasr_file_*): voller Kontext, Strahlbreite 4 wie im Benchmark des
Herstellers. Die Livefunktion (tinyasr_session_*) wird hier nicht gemessen.

Ein Server lädt ein Sprachpaket (TINYASR_PAKET, Vorgabe fr-de) und erkennt je
Anfrage genau eine Sprache. Eine Sprache, die das Paket nicht enthält, ist ein
Fehler (HTTP 400) und kein stiller Rückfall. Einen Initial-Prompt kennt das
Modell nicht; ein mitgeschicktes `prompt` wird angenommen, aber nicht
ausgewertet, und der Antwort-Header X-Prompt-Ignored macht das sichtbar. Auch
`temperature` hat keine Wirkung, die Erkennung ist deterministisch.

Alle Aufrufe laufen auf einem einzigen Thread: Die Objekte der Bibliothek sind
nicht threadsicher, und ihre Hilfsthreads erben die Kernbindung des Aufrufers.
Gebunden wird auf die großen Kerne, wie es der Header der Bibliothek empfiehlt.
"""
from __future__ import annotations

import ctypes
import gzip
import io
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
import soxr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, Response

log = logging.getLogger("tinyasr-server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

BIBLIOTHEK = os.environ.get("TINYASR_LIB", "/opt/tinyasr/libtinyasr.so")
MODELLE = Path(os.environ.get("TINYASR_MODELLE", "/hf_models/TelegramMessenger--TinyASR/models"))
PAKET = os.environ.get("TINYASR_PAKET", "fr-de")
SPRACHE = os.environ.get("TINYASR_SPRACHE", "de")
THREADS = int(os.environ.get("TINYASR_THREADS", "4"))
STRAHLBREITE = int(os.environ.get("TINYASR_BEAM", "0"))  # 0: Vorgabe der Bibliothek (4)
MODELL_ID = f"tinyasr-{PAKET}"
RATE = 16_000
BLOCK = RATE * 10  # Die Bibliothek arbeitet mit gleitendem Fenster; 10-s-Blöcke reichen.
FEHLERPUFFER = 512

app = FastAPI(title="tinyasr", version="0.1.0")
werk = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tinyasr")
lib: ctypes.CDLL | None = None
modelle: int | None = None
sprachen: list[str] = []


def _bibliothek() -> ctypes.CDLL:
    zeiger, text = ctypes.c_void_p, ctypes.c_char_p
    b = ctypes.CDLL(BIBLIOTHEK)
    signaturen = {
        "tinyasr_version": (ctypes.c_uint32, []),
        "tinyasr_load_file": (zeiger, [text, text, text, ctypes.c_size_t]),
        "tinyasr_set_threads": (None, [zeiger, ctypes.c_uint32]),
        "tinyasr_lang_count": (ctypes.c_uint32, [zeiger]),
        "tinyasr_lang": (text, [zeiger, ctypes.c_uint32]),
        "tinyasr_file_new": (zeiger, [zeiger, text, ctypes.c_uint32, text, ctypes.c_size_t]),
        "tinyasr_file_push": (None, [zeiger, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]),
        "tinyasr_file_finish": (None, [zeiger]),
        "tinyasr_file_next": (text, [zeiger]),
        "tinyasr_file_free": (None, [zeiger]),
    }
    for name, (rueckgabe, argumente) in signaturen.items():
        f = getattr(b, name)
        f.restype, f.argtypes = rueckgabe, argumente
    return b


def _grosse_kerne() -> set[int]:
    """Kerne mit mindestens 90 % der höchsten cpu_capacity, soweit wir sie nutzen dürfen."""
    kapazitaet = {}
    for kern in os.sched_getaffinity(0):
        p = Path(f"/sys/devices/system/cpu/cpu{kern}/cpu_capacity")
        if p.exists():
            kapazitaet[kern] = int(p.read_text())
    if not kapazitaet:
        return set()
    grenze = 0.9 * max(kapazitaet.values())
    return {k for k, wert in kapazitaet.items() if wert >= grenze}


def _entpackt(name: str) -> str:
    """Die Bibliothek liest nur unkomprimierte Dateien; das Repo liefert .gz."""
    ziel = Path("/tmp") / name
    if not ziel.exists():
        ziel.write_bytes(gzip.decompress((MODELLE / f"{name}.gz").read_bytes()))
    return str(ziel)


def _laden() -> None:
    global lib, modelle, sprachen
    kerne = _grosse_kerne()
    if kerne:
        os.sched_setaffinity(0, kerne)
    b = _bibliothek()
    fehler = ctypes.create_string_buffer(FEHLERPUFFER)
    t0 = time.perf_counter()
    m = b.tinyasr_load_file(_entpackt(f"{PAKET}.tzf").encode(), _entpackt("silero_vad.onnx").encode(),
                            fehler, FEHLERPUFFER)
    if not m:
        raise RuntimeError(f"TinyASR lädt {PAKET} nicht: {fehler.value.decode(errors='replace')}")
    b.tinyasr_set_threads(m, THREADS)
    sprachen = [b.tinyasr_lang(m, i).decode() for i in range(b.tinyasr_lang_count(m))]
    lib, modelle = b, m
    log.info("Geladen in %.2fs: %s, Sprachen %s, Bibliothek Version %d, %d Threads auf Kernen %s",
             time.perf_counter() - t0, PAKET, sprachen, b.tinyasr_version(), THREADS, sorted(kerne))


@app.on_event("startup")
def startup() -> None:
    werk.submit(_laden).result()


def _pcm(roh: bytes) -> np.ndarray:
    daten, rate = soundfile.read(io.BytesIO(roh), dtype="float32", always_2d=True)
    mono = daten.mean(axis=1)
    if rate != RATE:
        mono = soxr.resample(mono, rate, RATE)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _erkennen(pcm: np.ndarray, sprache: str) -> list[dict]:
    fehler = ctypes.create_string_buffer(FEHLERPUFFER)
    f = lib.tinyasr_file_new(modelle, sprache.encode(), STRAHLBREITE, fehler, FEHLERPUFFER)
    if not f:
        raise ValueError(fehler.value.decode(errors="replace"))
    woerter: list[dict] = []

    def abholen() -> None:
        while (stueck := lib.tinyasr_file_next(f)) is not None:
            woerter.extend(json.loads(stueck))

    try:
        for start in range(0, len(pcm), BLOCK):
            block = pcm[start:start + BLOCK]
            lib.tinyasr_file_push(f, block.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(block))
            abholen()
        lib.tinyasr_file_finish(f)
        abholen()
    finally:
        lib.tinyasr_file_free(f)
    return woerter


def _text(woerter: list[dict]) -> str:
    """`join` heißt: ohne Leerzeichen an das vorige Wort."""
    return "".join(w["text"] if w.get("join") else f" {w['text']}" for w in woerter).strip()


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if modelle else "loading", "model": MODELL_ID, "sprachen": sprachen,
            "threads": THREADS}


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": MODELL_ID, "object": "model", "owned_by": "TelegramMessenger"}]}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str | None = Form(None),
                         language: str = Form(SPRACHE), prompt: str | None = Form(None),
                         temperature: float = Form(0.0),
                         response_format: str = Form("json")) -> Response:
    if response_format not in ("json", "text", "verbose_json"):
        raise HTTPException(400, f"response_format '{response_format}' gibt es hier nicht")
    if language.lower() not in {s.lower() for s in sprachen}:
        raise HTTPException(400, f"Paket {PAKET} kennt {sprachen}, nicht '{language}'")
    try:
        pcm = await run_in_threadpool(_pcm, await file.read())
    except soundfile.LibsndfileError as e:
        raise HTTPException(400, f"Audio nicht lesbar: {e}") from e
    dauer = len(pcm) / RATE
    t0 = time.perf_counter()
    try:
        woerter = await run_in_threadpool(lambda: werk.submit(_erkennen, pcm, language).result())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    wand = time.perf_counter() - t0
    log.info("%.1fs Audio in %.3fs (%.0f-fache Echtzeit), %d Wörter", dauer, wand,
             dauer / max(wand, 1e-6), len(woerter))
    kopf = {"X-Prompt-Ignored": "1" if prompt else "0", "X-Audio-Duration": f"{dauer:.3f}",
            "X-Recognition-Time": f"{wand:.3f}"}
    text = _text(woerter)
    if response_format == "text":
        return PlainTextResponse(text, headers=kopf)
    antwort: dict = {"text": text}
    if response_format == "verbose_json":
        antwort |= {"language": language, "duration": dauer,
                    "words": [{"word": w["text"], "start": w["start"], "end": w["end"]} for w in woerter]}
    return JSONResponse(antwort, headers=kopf)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8019")))
