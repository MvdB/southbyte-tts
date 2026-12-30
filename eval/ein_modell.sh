#!/usr/bin/env bash
# Misst EIN TTS-Modell mit mehreren Stimmen, je N=3, so wie die Suite:
# Rundlauf gegen Whisper, danach Rescoring mit Voxtral-Mini. Ohne das
# Rescoring erscheint ein Lauf nicht auf der Ergebnisseite.
#
#   ./eval/ein_modell.sh <startskript> <container> <port> <lauf>=<stimme> ...
#
#   ./eval/ein_modell.sh serving/run_neutts.sh neutts-tts 8022 \
#     neutts-jonas=jonas neutts-lena=lena neutts-felix=felix neutts-de-f1=de_f1
#
#   NUR_PRUEFEN=1 …              nur die Voraussetzungen pruefen, nichts starten
#   JUDGE_MODELS_DIR=/archiv …   Judges aus einem anderen Ordner als das Modell
#   PROBE=5 …                    Kurzlauf mit den ersten 5 Faellen, je einmal,
#                                nach results/probe_… (nie veroeffentlicht)
#
# Die Judges laufen nacheinander, nie beide zugleich: erst sprechen und mit
# Whisper werten, dann alle Laeufe am Stueck mit Voxtral-Mini. Was das Skript
# startet, stoppt es auch wieder.
set -euo pipefail
cd "$(dirname "$0")/.."

(($# >= 4)) || { sed -n '2,20p' "$0"; exit 2; }
START="$1" CONTAINER="$2" PORT="$3"; shift 3
STAND="${STAND:-$(date +%F)}"
WARTEN_S="${WARTEN_S:-900}"
PROBE="${PROBE:-0}"
JUDGE_MODELS_DIR="${JUDGE_MODELS_DIR:-${HF_MODELS_DIR:-$HOME/hf_models}}"
STT=http://127.0.0.1:8007 STT2=http://127.0.0.1:8006
if ((PROBE > 0)); then VORSATZ="results/probe_${STAND}" UMFANG=(--limit "$PROBE" --repeats 1)
else VORSATZ="results/${STAND}_suite" UMFANG=(--repeats 3); fi

# ── Voraussetzungen: alle pruefen, dann erst abbrechen ──────────────────────
maengel=0
mangel() { echo "✗ $*" >&2; maengel=$((maengel + 1)); }
[[ -x "$START" ]] || mangel "Startskript fehlt: $START"
for m in openai--whisper-large-v3 mistralai--Voxtral-Mini-3B-2507; do
  [[ -f "$JUDGE_MODELS_DIR/$m/config.json" || -f "$JUDGE_MODELS_DIR/$m/params.json" ]] \
    || mangel "Judge fehlt: $JUDGE_MODELS_DIR/$m (JUDGE_MODELS_DIR auf das Archiv setzen?)"
done
for p in "$PORT" 8006 8007; do
  [[ -z "$(ss -Hltn "sport = :$p")" ]] || mangel "Port $p ist belegt"
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] \
  || mangel "auf der GPU laeuft schon etwas (nvidia-smi)"
for l in "$@"; do
  [[ "$l" == ?*=?* ]] || { mangel "erwartet <lauf>=<stimme>, nicht '$l'"; continue; }
  [[ ! -e "${VORSATZ}_${l%%=*}" ]] || mangel "Ergebnis gibt es schon: ${VORSATZ}_${l%%=*}"
done
((maengel == 0)) || { echo "$maengel Mangel/Maengel, nichts gestartet." >&2; exit 1; }
echo "✓ Voraussetzungen erfuellt: $# Laeufe nach ${VORSATZ}_…"
[[ -z "${NUR_PRUEFEN:-}" ]] || exit 0

warte() {  # warte <container> <url>
  local ende=$((SECONDS + WARTEN_S)) bereit='"status": ?"ok"|"object": ?"list"'
  until [[ "$(curl -sf --max-time 5 "$2")" =~ $bereit ]]; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" != true ]]; then
      echo "✗ $1 ist beendet, letzte Zeilen:" >&2; docker logs --tail 30 "$1" >&2; return 1
    fi
    ((SECONDS < ende)) || { echo "✗ $1 nach ${WARTEN_S}s nicht bereit" >&2; return 1; }
    sleep 3
  done
}
trap 'docker stop "$CONTAINER" whisper-judge voxtral-mini-judge >/dev/null 2>&1 || true' EXIT
mkdir -p results

# ── 1. Sprechen und mit Whisper werten ──────────────────────────────────────
"$START"; warte "$CONTAINER" "http://127.0.0.1:$PORT/health"
HF_MODELS_DIR="$JUDGE_MODELS_DIR" ./serving/run_whisper_judge.sh; warte whisper-judge "$STT/v1/models"
fertig=()
for l in "$@"; do
  aus="${VORSATZ}_${l%%=*}"
  echo "[$(date +%H:%M:%S)] START ${l%%=*} (Stimme ${l#*=})"
  if python3 eval/roundtrip_eval.py --testset testset/german_tts_v1.jsonl --tts "http://127.0.0.1:$PORT" \
       --stt "$STT" --voice "${l#*=}" "${UMFANG[@]}" --out "$aus" >"$aus.log" 2>&1; then
    fertig+=("$aus")
    ((PROBE == 0)) || touch "$aus/.nicht-veroeffentlichen"
    echo "[$(date +%H:%M:%S)] FERTIG ${l%%=*}"
  else
    echo "[$(date +%H:%M:%S)] ✗ ${l%%=*}, siehe $aus.log" >&2
  fi
done
docker stop "$CONTAINER" whisper-judge >/dev/null
((${#fertig[@]} > 0)) || { echo "✗ kein Lauf gelungen" >&2; exit 1; }

# ── 2. Dieselben Clips mit dem Zweit-Judge ──────────────────────────────────
HF_MODELS_DIR="$JUDGE_MODELS_DIR" ./serving/run_voxtral_mini_judge.sh; warte voxtral-mini-judge "$STT2/v1/models"
python3 eval/rescore_with_judge.py --stt2 "$STT2" "${fertig[@]}"

# ── 3. Ergebnis ─────────────────────────────────────────────────────────────
python3 - "${fertig[@]}" <<'P'
import json, pathlib, sys
print(f"\n{'Lauf':<44}{'WER (Cap)':>10}{'WER roh':>9}{'CER':>7}{'Judge 2':>9}{'Fehler':>8}")
for p in map(pathlib.Path, sys.argv[1:]):
    s = json.loads((p / "summary.json").read_text())
    j2 = p / "rescore_judge2.json"
    w2 = json.loads(j2.read_text()).get("wer_judge2_mean") if j2.exists() else None
    print(f"{p.name:<44}{s.get('wer_capped_mean')!s:>10}{s.get('wer_mean')!s:>9}{s.get('cer_mean')!s:>7}{w2!s:>9}"
          f"{s.get('n_error')!s:>8}")
P
((${#fertig[@]} == $#)) || { echo "✗ nur ${#fertig[@]} von $# Laeufen gelungen" >&2; exit 1; }
