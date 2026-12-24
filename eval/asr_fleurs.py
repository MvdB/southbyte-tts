#!/usr/bin/env python3
"""ASR auf FLEURS-Deutsch: 862 Aufnahmen echter Menschen statt synthetischer Stimmen.

Die beiden eigenen Saetze (judge_bench.py, asr_szenen.py) bestehen aus TTS-Audio.
Das ist sauber und trennt starke Modelle kaum. FLEURS (google/fleurs, CC-BY-4.0)
liest Wikipedia-Saetze mit Eigennamen vor, aufgenommen mit gewoehnlichen Mikrofonen.

Zahlen: Ein Modell schreibt "2", das andere "zwei", beide haben richtig gehoert.
Deshalb werden Ziffern auf beiden Seiten ausgeschrieben, und die Hauptzahl zaehlt
nur Saetze, deren Referenz keine Ziffern enthaelt; alle Saetze stehen daneben.
WER und CER sind Korpuswerte (Fehler durch Woerter ueber alle Saetze), die Spanne
ist ein 95-%-Bootstrap ueber die Saetze. Jeder Satz kommt von bis zu drei Personen,
gezogen wird deshalb satz- und nicht aufnahmeweise.

FLEURS ist oeffentlich: Ob ein Hersteller damit trainiert hat, ist von aussen nicht
zu sehen.

  python3 eval/asr_fleurs.py holen
  python3 eval/asr_fleurs.py messen --stt http://127.0.0.1:8007 --label whisper-large-v3
  python3 eval/asr_fleurs.py tabelle results/asr_fleurs/*.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import re
import sys
import tarfile
import time
import unicodedata
import urllib.request
import wave
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
from asr_szenen import transkribieren  # noqa: E402
from judge_bench import formularfelder  # noqa: E402
from roundtrip_eval import edit_distance, stt_model_id  # noqa: E402

DATEN = HIER.parent / "testset" / "fleurs_de"
FASSUNG = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
QUELLE = f"https://huggingface.co/datasets/google/fleurs/resolve/{FASSUNG}/data/de_de"
AUDIO_SHA = "e86b42dfcdef7499"

EINER = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn "
         "fünfzehn sechzehn siebzehn achtzehn neunzehn").split()
ZEHNER = "- - zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()


def in_worten(n: int) -> str:
    """Ganze Zahl als deutsches Wort; 1100 bis 1999 wie eine Jahreszahl gelesen."""
    if n < 20:
        return EINER[n]
    if n < 100:
        z, e = divmod(n, 10)
        return ZEHNER[z] if not e else ("ein" if e == 1 else EINER[e]) + "und" + ZEHNER[z]
    if n < 1000 or 1100 <= n < 2000:
        h, rest = divmod(n, 100)
        return ("ein" if h == 1 else in_worten(h)) + "hundert" + (in_worten(rest) if rest else "")
    if n < 1_000_000:
        t, rest = divmod(n, 1000)
        return ("ein" if t == 1 else in_worten(t)) + "tausend" + (in_worten(rest) if rest else "")
    return " ".join(EINER[int(z)] for z in str(n))


def vergleichbar(text: str) -> str:
    """Kleinschreibung, Ziffern ausgeschrieben, nur Wortzeichen; Akzente fallen, Umlaute bleiben."""
    t = unicodedata.normalize("NFC", text).lower()
    t = "".join(z if z in "äöüß" else "".join(b for b in unicodedata.normalize("NFD", z)
                                               if not unicodedata.combining(b)) for z in t)
    t = re.sub(r"(?<=\d)[.   ](?=\d{3}(?!\d))", "", t)          # 10.000 und 10 000
    t = re.sub(r"(\d+),(\d+)", lambda m: f"{in_worten(int(m[1]))} komma "
               + " ".join(EINER[int(z)] for z in m[2]), t)
    t = t.replace("%", " prozent ").replace("&", " und ")
    t = re.sub(r"\d+", lambda m: f" {in_worten(int(m[0]))} ", t)
    t = re.sub(r"['’`]", "", t)
    return " ".join(re.sub(r"[^a-zäöüß]+", " ", t).split())


def holen() -> int:
    DATEN.mkdir(parents=True, exist_ok=True)
    archiv = DATEN / "test.tar.gz"
    for name, ziel in (("test.tsv", DATEN / "test.tsv"), ("audio/test.tar.gz", archiv)):
        if not ziel.exists():
            print(f"lade {name}", flush=True)
            urllib.request.urlretrieve(f"{QUELLE}/{name}", ziel)
    h = hashlib.sha256()
    with archiv.open("rb") as f:
        while teil := f.read(8 << 20):
            h.update(teil)
    if not h.hexdigest().startswith(AUDIO_SHA):
        print(f"✗ {archiv}: Pruefsumme stimmt nicht, Datei bitte entfernen und neu holen", file=sys.stderr)
        return 1
    with tarfile.open(archiv) as t:
        t.extractall(DATEN, filter="data")
    import soundfile  # nur hier noetig

    for pfad in (DATEN / "test").glob("*.wav"):  # Float-WAV versteht nicht jeder Server
        ton, rate = soundfile.read(pfad, dtype="float32")
        soundfile.write(pfad, ton, rate, subtype="PCM_16")
    print(f"{len(saetze())} Aufnahmen in {DATEN}")
    return 0


def saetze() -> list[dict]:
    with (DATEN / "test.tsv").open(encoding="utf-8", newline="") as f:
        zeilen = [z for z in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if z]
    return [{"satz": z[0], "datei": z[1], "referenz": z[2]} for z in zeilen]


def zaehlen(hyp: str, ref: str) -> dict[str, int]:
    h, r = vergleichbar(hyp), vergleichbar(ref)
    return {"wf": edit_distance(h.split(), r.split()), "wn": len(r.split()),
            "zf": edit_distance(list(h), list(r)), "zn": len(r)}


def messen(a: argparse.Namespace) -> int:
    if not (DATEN / "test.tsv").exists():
        print("✗ FLEURS fehlt: python3 eval/asr_fleurs.py holen", file=sys.stderr)
        return 1
    alle = saetze()[: a.anzahl or None]
    felder, modell = formularfelder(a.feld), stt_model_id(a.stt)

    def eine(s: dict) -> dict:
        pfad = DATEN / "test" / s["datei"]
        with wave.open(str(pfad)) as w:
            dauer = w.getnframes() / w.getframerate()
        t0 = time.perf_counter()
        try:
            hyp, fehler = transkribieren(a.stt, modell, pfad.read_bytes(), a.prompt, felder, a.chat_kwargs), None
        except Exception as e:  # noqa: BLE001 - zaehlt als leere Antwort und steht im Ergebnis
            hyp, fehler = "", f"{type(e).__name__}: {e}"[:200]
        return {**s, "transkript": hyp, "fehler": fehler, "dauer": round(dauer, 2),
                "sekunden": round(time.perf_counter() - t0, 3), **zaehlen(hyp, s["referenz"])}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        zeilen = list(pool.map(eine, alle))
    wand = time.perf_counter() - t0
    erg = {"label": a.label, "modell": modell, "prompt": a.prompt, "felder": felder,
           "chat_template_kwargs": a.chat_kwargs, "parallel": a.parallel, "wanduhr_s": round(wand, 1),
           "audio_s": round(sum(z["dauer"] for z in zeilen), 1), "zeilen": zeilen}
    erg = {**erg, "kennzahlen": kennzahlen(erg)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.label}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    ausgeben([erg])
    fehler = [z for z in zeilen if z["fehler"]]
    if fehler:
        print(f"✗ {len(fehler)} Anfragen gescheitert, z. B. {fehler[0]['datei']}: {fehler[0]['fehler']}", file=sys.stderr)
    return 1 if fehler else 0


def quote(zeilen: list[dict], art: str = "w") -> float:
    return sum(z[art + "f"] for z in zeilen) / max(sum(z[art + "n"] for z in zeilen), 1)


def spanne(zeilen: list[dict], n: int = 1000) -> tuple[float, float]:
    je_satz: dict[str, list[int]] = {}
    for z in zeilen:
        s = je_satz.setdefault(z["satz"], [0, 0])
        s[0] += z["wf"]
        s[1] += z["wn"]
    paare, zufall = list(je_satz.values()), random.Random(0)
    werte = sorted(sum(p[0] for p in zug) / sum(p[1] for p in zug)
                   for zug in (zufall.choices(paare, k=len(paare)) for _ in range(n)))
    return werte[int(n * 0.025)], werte[int(n * 0.975)]


def ohne_ziffern(zeilen: list[dict]) -> list[dict]:
    return [z for z in zeilen if not re.search(r"\d", z["referenz"])]


def kennzahlen(e: dict) -> dict:
    """Was die Ergebnisseite zeigt (southbyte-results/feeds.py liest genau dieses Feld)."""
    kern = ohne_ziffern(e["zeilen"])
    u, o = spanne(kern)
    return {"aufnahmen": len(kern), "aufnahmen_alle": len(e["zeilen"]), "wer": round(quote(kern), 4),
            "wer_von": round(u, 4), "wer_bis": round(o, 4), "cer": round(quote(kern, "z"), 4),
            "wer_alle": round(quote(e["zeilen"]), 4), "echtzeit": round(e["audio_s"] / e["wanduhr_s"], 1)}


def ausgeben(ergebnisse: list[dict]) -> None:
    print(f"{'Modell':52} {'WER':>6} {'95 %':>15} {'CER':>6} {'WER alle':>9} {'x Echtzeit':>11}")
    werte = {e["label"]: kennzahlen(e) for e in ergebnisse}
    for label, k in sorted(werte.items(), key=lambda paar: paar[1]["wer"]):
        print(f"{label:52} {k['wer']:6.1%} {k['wer_von']:7.1%}–{k['wer_bis']:<6.1%} {k['cer']:6.1%} "
              f"{k['wer_alle']:9.1%} {k['echtzeit']:10.0f}x")
    erste = next(iter(werte.values()))
    print(f"({erste['aufnahmen']} von {erste['aufnahmen_alle']} Aufnahmen ohne Ziffern in der Referenz)")


def tabelle(a: argparse.Namespace) -> int:
    ausgeben([json.loads(p.read_text(encoding="utf-8")) for p in a.dateien])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="befehl", required=True)
    sub.add_parser("holen")
    m = sub.add_parser("messen")
    m.add_argument("--stt", required=True)
    m.add_argument("--label", required=True)
    m.add_argument("--out", type=Path, default=HIER.parent / "results" / "asr_fleurs")
    m.add_argument("--parallel", type=int, default=8)
    m.add_argument("--anzahl", type=int, default=0, help="nur die ersten N Aufnahmen (Probelauf)")
    m.add_argument("--ohne-prompt", action="store_true", help="wirkungslos, hier geht nie ein Initial-Prompt mit")
    m.add_argument("--prompt", default=None)
    m.add_argument("--feld", action="append", default=[], metavar="NAME=WERT")
    m.add_argument("--chat-kwargs", type=json.loads, default=None, metavar="JSON")
    t = sub.add_parser("tabelle")
    t.add_argument("dateien", nargs="+", type=Path)
    a = ap.parse_args()
    return holen() if a.befehl == "holen" else messen(a) if a.befehl == "messen" else tabelle(a)


if __name__ == "__main__":
    raise SystemExit(main())
