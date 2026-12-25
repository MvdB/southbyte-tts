#!/usr/bin/env bash
# Misst die Sprechertrennung (DER) von Nemotron-3.5-Transcribe auf den vier
# Besprechungsszenen — derselbe Weg wie am 06.12.2026 fuer southbyte-transkript,
# aber mit waehlbarer Fassung des Modells.
#
#   ./eval/stt_sprecher.sh bf16          # startet das Modell, misst, stoppt es
#   ./eval/stt_sprecher.sh bf16 nvfp4
#
# Beteiligt sind drei Teile: das Modell (serving/run_nemotron_transcribe.sh), der
# Adapter aus demselben Image (dienst.py: Sprechersegmente aus der Antwort) und
# vergleich_der.py aus southbyte-transkript, das im Kombi-Image laeuft, weil dort
# NeMo fuer die DER-Rechnung liegt.
# Vergleichswerte vom 06.12.2026, DER streng im Mittel: Nemotron-3-Diarization
# 13,9 %, Transcribe NVFP4 13,5 %.
set -euo pipefail
cd "$(dirname "$0")/.."

STAND="${STAND:-$(date +%F)}"
WARTEN_S="${WARTEN_S:-900}"
TRANSKRIPT="$(realpath "${TRANSKRIPT:-../southbyte-transkript}")"
ADAPTER_IMAGE="${ADAPTER_IMAGE:-southbyte-transkript-transcribe:lokal}"
KOMBI_IMAGE="${KOMBI_IMAGE:-ghcr.io/mvdb/southbyte-transkript-kombi:0.3.0}"
ZIEL="$PWD/results/diarisierung"
mkdir -p "$ZIEL"

aufraeumen() { docker rm -f transcribe-adapter >/dev/null 2>&1 || true; }
trap aufraeumen EXIT

bereit() {  # bereit <url> <muster> <container>
  local ende=$((SECONDS + WARTEN_S))
  until curl -sf --max-time 5 "$1" | grep -q "$2"; do
    [[ "$(docker inspect -f '{{.State.Running}}' "$3" 2>/dev/null)" == true ]] \
      || { echo "✗ $3 ist beendet:" >&2; docker logs --tail 30 "$3" >&2; return 1; }
    ((SECONDS < ende)) || { echo "✗ $3 nach ${WARTEN_S}s nicht bereit" >&2; return 1; }
    sleep 3
  done
}

(($#)) || set -- bf16 nvfp4
for fassung in "$@"; do
  echo "== $fassung  $(date +%T)"
  FASSUNG="$fassung" ./serving/run_nemotron_transcribe.sh
  bereit http://127.0.0.1:8016/v1/models transcribe nemotron-transcribe
  aufraeumen
  docker run -d --name transcribe-adapter --network host -w /opt/dienste \
    -e VLLM_URL=http://127.0.0.1:8016 -e PORT=8020 "$ADAPTER_IMAGE" python3 dienst.py >/dev/null
  bereit http://127.0.0.1:8020/health '"ok"' transcribe-adapter
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -w /daten \
    -v "$TRANSKRIPT/eval:/eval:ro" -v "$PWD/testset/diarisierung:/daten:ro" -v "$ZIEL:/raus" \
    --entrypoint python3 "$KOMBI_IMAGE" /eval/vergleich_der.py --manifest manifest.jsonl \
    --dienst "transcribe-$fassung=http://127.0.0.1:8020" --ziel "/raus/der_transcribe-$fassung-$STAND.json"
  aufraeumen
  docker stop nemotron-transcribe >/dev/null
done
echo "== fertig  $(date +%T)"
