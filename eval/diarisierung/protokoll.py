"""Sprecherzugeordnetes Protokoll: Diarisierung liefert wer/wann, Whisper den Text.

Transkribiert JE REDEBEITRAG statt am Stueck — dann passen Sprecher und Text
ohne Zuordnungsheuristik zusammen. Aufeinanderfolgende Segmente desselben
Sprechers mit weniger als einer Sekunde Luecke werden vorher zusammengefasst;
die Diarisierung zerlegt einen Beitrag sonst in viele Schnipsel.
"""
import json, io, urllib.request, sys
from pathlib import Path
import soundfile as sf
import numpy as np

import argparse
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--audio", required=True)
_ap.add_argument("--labels", required=True)
_ap.add_argument("--ziel", required=True)
_ap.add_argument("--sprache", default="de", help="ISO-Kuerzel fuer das ASR-Modell")
_ap.add_argument("--asr", default="http://localhost:8007/v1/audio/transcriptions")
_a = _ap.parse_args()
WAV, LABELS, ZIEL = _a.audio, _a.labels, _a.ziel
ASR = _a.asr
LUECKE = 1.0      # Sekunden, bis zu der zusammengefasst wird
MINDEST = 0.6     # kuerzere Beitraege gar nicht erst transkribieren

seg = []
for z in Path(LABELS).read_text().splitlines():
    t = z.split()
    if len(t) == 3:
        seg.append((float(t[0]), float(t[1]), t[2]))
seg.sort()

beitraege = []
for start, ende, wer in seg:
    if beitraege and beitraege[-1][2] == wer and start - beitraege[-1][1] <= LUECKE:
        beitraege[-1] = (beitraege[-1][0], max(beitraege[-1][1], ende), wer)
    else:
        beitraege.append((start, ende, wer))
print(f"{len(seg)} Segmente → {len(beitraege)} Redebeiträge", flush=True)

audio, rate = sf.read(WAV, dtype="float32")

def transkribiere(stueck):
    puffer = io.BytesIO(); sf.write(puffer, stueck, rate, format="WAV", subtype="PCM_16")
    g = "----x"; teile = []
    for feld, wert in (("model", "whisper-large-v3"), ("language", _a.sprache)):
        teile.append(f'--{g}\r\nContent-Disposition: form-data; name="{feld}"\r\n\r\n{wert}\r\n'.encode())
    teile.append(f'--{g}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                 f'Content-Type: audio/wav\r\n\r\n'.encode() + puffer.getvalue() + b"\r\n")
    teile.append(f"--{g}--\r\n".encode())
    req = urllib.request.Request(ASR, data=b"".join(teile),
                                 headers={"Content-Type": f"multipart/form-data; boundary={g}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read()).get("text", "").strip()

raus = []
for i, (start, ende, wer) in enumerate(beitraege, 1):
    if ende - start < MINDEST:
        raus.append({"start": start, "ende": ende, "sprecher": wer, "text": ""}); continue
    stueck = audio[int(start * rate):int(ende * rate)]
    try:
        text = transkribiere(stueck)
    except Exception as e:
        text = f"[ASR-Fehler: {type(e).__name__}]"
    raus.append({"start": start, "ende": ende, "sprecher": wer, "text": text})
    if i % 20 == 0:
        print(f"  {i}/{len(beitraege)}", flush=True)

Path(ZIEL).write_text(json.dumps(raus, ensure_ascii=False, indent=1), encoding="utf-8")
mit = sum(1 for r in raus if r["text"] and not r["text"].startswith("["))
print(f"{len(raus)} Beiträge, {mit} mit Text → {ZIEL}")
