#!/usr/bin/env python3
"""ASR auf den Besprechungsszenen der Diarisierung — WER je Szene gegen den bekannten Text.

Die vier Szenen aus eval/diarisierung/baue_testaudio.py (testset/diarisierung/*.wav)
sind aus TTS-Stimmen gebaut, ihr Inhalt ist also bekannt: die Beiträge in Reihenfolge.
Anders als die Judge-Kalibrierung (Einzelsätze, judge_bench.py) misst das hier
mehrere Sprecher, Wechsel, kurze Einwürfe und Überlappung in einer Aufnahme — näher
an dem, was southbyte-transkript transkribiert.

Die Referenzen sind mit ae/oe/ue/ss geschrieben; verglichen wird deshalb nach
normalize() aus roundtrip_eval mit Umlauten auf ae/oe/ue und ß auf ss gefaltet.
In der Überlappungsszene ist die Wortfolge nicht eindeutig (zwei Sprecher zugleich);
ihre WER steht daneben, zählt aber nicht in den Mittelwert ohne Überlappung.

Aufruf:
  python3 eval/asr_szenen.py --stt http://127.0.0.1:8007 --label whisper-large-v3

Mit --szenen ORDNER laufen stattdessen fremde Szenen: szenen.json (Name -> Beitraege mit
"text") und je Szene eine WAV, z. B. die deutsch-englischen aus southbyte-transkript/eval/gemischt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
sys.path.insert(0, str(HIER / "diarisierung"))
from baue_testaudio import SZENEN  # noqa: E402
from judge_bench import formularfelder, transcribe_chat_kwargs  # noqa: E402
from roundtrip_eval import ASR_VERBATIM_PROMPT, normalize, stt_model_id, wer  # noqa: E402

TESTSET = HIER.parent / "testset" / "diarisierung"
UEBERLAPPUNG = {"2sprecher_ueberlappung"}
_FALTEN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def vergleichbar(text: str) -> str:
    return normalize(text).translate(_FALTEN)


def transkribieren(url: str, modell: str, wav: bytes, prompt: str | None, felder: dict[str, str],
                   chat_kwargs: dict | None) -> str:
    if chat_kwargs is not None:
        return transcribe_chat_kwargs(url, modell, wav, chat_kwargs, prompt)
    r = requests.post(f"{url}/v1/audio/transcriptions",
                      files={"file": ("szene.wav", wav, "audio/wav")},
                      data={"model": modell, "language": "de", "temperature": 0.0,
                            **({"prompt": prompt} if prompt else {}), **felder},
                      timeout=600)
    r.raise_for_status()
    return r.json()["text"].strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=str(HIER.parent / "results" / "asr_szenen"))
    ap.add_argument("--ohne-prompt", action="store_true",
                    help="keinen Initial-Prompt mitschicken (Modelle, die ihn nicht kennen)")
    ap.add_argument("--feld", action="append", default=[], metavar="NAME=WERT",
                    help="zusaetzliches Formularfeld, z. B. transcript_mode=clean")
    ap.add_argument("--chat-kwargs", type=json.loads, default=None, metavar="JSON",
                    help='chat_template_kwargs, z. B. \'{"language": "German", "digits": false}\'')
    ap.add_argument("--prompt", default=None, help="eigene Anweisung statt des Initial-Prompts")
    ap.add_argument("--szenen", type=Path, default=None, metavar="ORDNER",
                    help="Ordner mit szenen.json und WAVs statt der Diarisierungsszenen")
    args = ap.parse_args()
    # Der Initial-Prompt gehoert zum ASR-Endpunkt; im Chat-Weg gilt nur eine eigene Anweisung.
    vorgabe = None if args.ohne_prompt or args.chat_kwargs is not None else ASR_VERBATIM_PROMPT
    prompt = args.prompt or vorgabe
    felder = formularfelder(args.feld)
    modell = stt_model_id(args.stt)
    if args.szenen:
        eigene = json.loads((args.szenen / "szenen.json").read_text(encoding="utf-8"))
        quellen = [(n, args.szenen, " ".join(b["text"] for b in beitraege)) for n, beitraege in eigene.items()]
    else:
        quellen = [(n, TESTSET, " ".join(t[1] for t in s["turns"])) for n, s in SZENEN.items()]
    zeilen = []
    for name, ordner, ref in quellen:
        wav = (ordner / f"{name}.wav").read_bytes()
        t0 = time.perf_counter()
        hyp = transkribieren(args.stt, modell, wav, prompt, felder, args.chat_kwargs)
        dt = time.perf_counter() - t0
        w = wer(vergleichbar(hyp), vergleichbar(ref))
        zeilen.append({"szene": name, "wer": round(w, 4), "sekunden": round(dt, 2),
                       "ueberlappung": name in UEBERLAPPUNG, "transkript": hyp, "referenz": ref})
        print(f"  {name:24} WER {w:.3f}  ({dt:.1f}s)")
    ohne = [z["wer"] for z in zeilen if not z["ueberlappung"]]
    erg = {"label": args.label, "modell": modell, "stt_url": args.stt, "prompt": prompt,
           "felder": felder, "chat_template_kwargs": args.chat_kwargs,
           "wer_mittel_ohne_ueberlappung": round(sum(ohne) / len(ohne), 4),
           "wer_ueberlappung": next((z["wer"] for z in zeilen if z["ueberlappung"]), None),
           "szenen": zeilen}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.label}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=2), encoding="utf-8")
    ueberlappung = "" if erg["wer_ueberlappung"] is None else f", Überlappung {erg['wer_ueberlappung']:.3f}"
    print(f"{args.label}: WER ohne Überlappung {erg['wer_mittel_ohne_ueberlappung']:.3f}{ueberlappung}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
