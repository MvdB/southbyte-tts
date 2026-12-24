#!/usr/bin/env python3
"""Demo-Seite fuer eine ECHTE Aufnahme ohne Wahrheit: Spuren plus Protokoll.

Unterschied zu baue_demo.py: dort gibt es eine gebaute Wahrheit und damit eine
DER. Hier nicht — eine echte Aufnahme hat keine Labels, solange sie niemand von
Hand setzt. Gezeigt wird deshalb, was das Modell sieht, nicht wie gut es ist.
Diese Seite belegt keine Guete; sie zeigt, wie die Ausgabe aussieht.

Der Text kommt NICHT aus dem Diarisierungsmodell — das kennt nur "wer wann".
Ein ASR-Modell (bei uns Whisper) liefert ihn je Redebeitrag, siehe
protokoll.py.

    python3 eval/diarisierung/baue_demo_aufnahme.py \
        --protokoll <pfad>/protokoll.json --audio <pfad>/aufnahme.mp3 \
        --titel "Beispielaufnahme" --ziel <pfad>/demo_aufnahme.html
"""
from __future__ import annotations

import argparse
import base64
import collections
import html
import json
from pathlib import Path

FARBEN = ["#00e676", "#29b6f6", "#ffa726", "#ef5350", "#ab47bc", "#26a69a", "#8d6e63", "#78909c"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protokoll", required=True, type=Path)
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--titel", default="Aufnahme")
    ap.add_argument("--ziel", required=True, type=Path)
    a = ap.parse_args()

    beitraege = json.loads(a.protokoll.read_text(encoding="utf-8"))
    ende = max(b["ende"] for b in beitraege)
    sprecher = sorted({b["sprecher"] for b in beitraege})
    farbe = {s: FARBEN[i % len(FARBEN)] for i, s in enumerate(sprecher)}

    red = collections.Counter()
    for b in beitraege:
        red[b["sprecher"]] += b["ende"] - b["start"]
    gesamt = sum(red.values())

    spur = "".join(
        f'<div class="seg" style="left:{b["start"]/ende*100:.3f}%;'
        f'width:{max((b["ende"]-b["start"])/ende*100, 0.15):.3f}%;'
        f'background:{farbe[b["sprecher"]]}" '
        f'title="{html.escape(b["sprecher"])} {b["start"]:.1f}–{b["ende"]:.1f}s"></div>'
        for b in beitraege)

    legende = "".join(
        f'<span class="leg"><i style="background:{farbe[s]}"></i>{html.escape(s)} · '
        f'{red[s]/60:.1f} min · {red[s]/gesamt:.0%}</span>' for s, _ in red.most_common())

    zeilen = []
    for b in beitraege:
        m, sek = divmod(int(b["start"]), 60)
        text = html.escape(b["text"]) if b["text"] else '<i class="leer">(zu kurz für Transkription)</i>'
        zeilen.append(
            f'<tr><td class="zeit">{m:02d}:{sek:02d}</td>'
            f'<td class="wer"><i style="background:{farbe[b["sprecher"]]}"></i>'
            f'{html.escape(b["sprecher"])}</td><td>{text}</td></tr>')

    b64 = base64.b64encode(a.audio.read_bytes()).decode()
    typ = "audio/mpeg" if a.audio.suffix.lower() == ".mp3" else "audio/wav"

    doc = f"""<!doctype html><html lang="de"><head><meta charset="utf-8">
<title>Diarisierung — {html.escape(a.titel)}</title><style>
:root{{color-scheme:dark}}
body{{background:#0d1117;color:#e6edf3;font:15px/1.65 system-ui,sans-serif;margin:0;padding:2rem;max-width:1150px}}
h1{{font-size:1.45rem;margin:0 0 .2rem}} .sub{{color:#9198a1;font-size:.86rem;margin:0 0 1.2rem}}
.hinweis{{color:#9198a1;border-left:3px solid #ffa726;padding:.6rem 1rem;background:#161b22;margin:1.2rem 0;font-size:.9rem}}
audio{{width:100%;height:34px;margin:.8rem 0}}
.spur{{position:relative;height:38px;background:#161b22;border:1px solid #30363d;border-radius:5px}}
.seg{{position:absolute;top:0;height:100%}}
.leg{{display:inline-flex;align-items:center;gap:.4rem;margin:.8rem 1.2rem .4rem 0;font-size:.85rem;color:#9198a1}}
.leg i,.wer i{{width:11px;height:11px;border-radius:3px;display:inline-block}}
table{{border-collapse:collapse;width:100%;margin-top:1rem;font-size:.9rem}}
td{{border-top:1px solid #21262d;padding:.45rem .6rem;vertical-align:top}}
.zeit{{color:#9198a1;font-family:ui-monospace,monospace;white-space:nowrap;width:3.5rem}}
.wer{{white-space:nowrap;width:7.5rem;color:#9198a1;display:flex;align-items:center;gap:.4rem}}
.leer{{color:#6e7681}}
footer{{color:#9198a1;font-size:.82rem;margin-top:2rem;border-top:1px solid #30363d;padding-top:1rem}}
</style></head><body>
<h1>Wer spricht wann — {html.escape(a.titel)}</h1>
<p class="sub">nvidia/Nemotron-3-Diarization · Text: whisper-large-v3 · DGX Spark (GB10) ·
{ende/60:.1f} min · {len(sprecher)} Sprecher · {len(beitraege)} Redebeiträge</p>
<div class="hinweis"><b>Echte Aufnahme, keine Gütemessung.</b> Zu einer echten Aufnahme gibt es
keine hinterlegte Wahrheit — es ist also nicht nachgerechnet, ob die Sprecherzuordnung stimmt;
gezeigt wird, was das Modell ausgibt. Belastbare Zahlen (DER) stehen im synthetischen Testsatz.
<br><b>Der Text kommt nicht aus dem Diarisierungsmodell.</b> Das kennt nur „wer wann";
die Wörter liefert ein ASR-Modell je Redebeitrag.</div>
<audio controls preload="none" src="data:{typ};base64,{b64}"></audio>
<div class="spur">{spur}</div>
<div>{legende}</div>
<table>{''.join(zeilen)}</table>
<footer>Sprecherkennungen sind Kanäle in der Reihenfolge des ersten Auftretens, keine Namen.</footer>
</body></html>"""
    a.ziel.write_text(doc, encoding="utf-8")
    print(f"Demo: {a.ziel} ({a.ziel.stat().st_size/1024/1024:.1f} MB, {len(beitraege)} Beiträge, "
          f"{len(sprecher)} Sprecher)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
