#!/usr/bin/env bash
# Vergleicht STT-Modelle auf den beiden vorhandenen Saetzen: Kalibrier-Audio
# (30 Clips, eval/judge_bench.py) und Besprechungsszenen (eval/asr_szenen.py).
#
# Startet jedes Modell, misst, stoppt es wieder — nie zwei gleichzeitig. Die
# Vergleichswerte (Rumble, Whisper) laufen am selben Tag mit; nur dann sagt ein
# Unterschied etwas ueber das Modell und nicht ueber die Umgebung.
#
#   ./eval/stt_vergleich.sh                           # alle
#   ./eval/stt_vergleich.sh cohere tinyasr            # Auswahl
#   ./eval/stt_vergleich.sh transcribe-bf16 transcribe-nvfp4
#   WHISPER_MODELS_DIR=/pfad/zum/archiv ./eval/stt_vergleich.sh whisper
#   SATZ=fleurs ./eval/stt_vergleich.sh               # echte Stimmen statt der eigenen Saetze
#
# Nemotron-3.5-Transcribe laeuft in zwei Fassungen und je mit zwei Anweisungen:
# "Language: as spoken" (so liefen alle Messungen bis Dezember 2026) und
# "Language: German", wie es die Modellkarte bei bekannter Sprache empfiehlt.
# Ob die feste Vorgabe englische Beitraege eindeutscht, zeigen die gemischten
# Szenen aus southbyte-transkript; deren WAVs liegen nur lokal.
#
# Beide Saetze bestehen aus synthetischer Sprache: sauber, ohne Raum und
# Nebengeraeusche. Sie trennen schwache von starken Modellen, starke
# untereinander kaum. Dafuer gibt es SATZ=fleurs (eval/asr_fleurs.py, einmal vorher
# "python3 eval/asr_fleurs.py holen").
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS="${RUNS:-results/judge_calib_qwen_v2}"
STAND="${STAND:-$(date +%F)}"
WARTEN_S="${WARTEN_S:-900}"
SATZ="${SATZ:-eigene}"   # eigene | fleurs
WHISPER_MODELS_DIR="${WHISPER_MODELS_DIR:-${HF_MODELS_DIR:-$HOME/hf_models}}"
VERBATIM="$(python3 -c 'import sys; sys.path.insert(0, "eval"); from roundtrip_eval import ASR_VERBATIM_PROMPT; print(ASR_VERBATIM_PROMPT)')"
RUMBLE_KWARGS='{"language": "German", "digits": false}'
RUMBLE_AUTO='{"digits": false}'
OHNE_DENKEN='{"enable_thinking": false}'
GEMISCHT="${GEMISCHT:-../southbyte-transkript/eval/gemischt}"

[[ $SATZ == fleurs || -f "$RUNS/results_raw.jsonl" ]] || { echo "Kalibrier-Audio fehlt: $RUNS (eval/make_judge_calib.sh)" >&2; exit 1; }

warte() {  # warte <container> <port>
  local ende=$((SECONDS + WARTEN_S))
  until curl -sf --max-time 5 "http://127.0.0.1:$2/v1/models" >/dev/null; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" != true ]]; then
      echo "✗ $1 ist beendet, letzte Zeilen:" >&2; docker logs --tail 30 "$1" >&2; return 1
    fi
    ((SECONDS < ende)) || { echo "✗ $1 nach ${WARTEN_S}s nicht bereit" >&2; return 1; }
    sleep 3
  done
}

messen() {  # messen <label> <port> <kalibrier-argumente...> -- <szenen-argumente...>
  local label="$1-$STAND" url="http://127.0.0.1:$2"; shift 2
  local kalib=()
  while [[ "$1" != -- ]]; do kalib+=("$1"); shift; done
  shift
  if [[ $SATZ == fleurs ]]; then
    python3 eval/asr_fleurs.py messen --stt "$url" --label "$label" "$@"; return
  fi
  python3 eval/judge_bench.py --judge "$url" --label "calib-v2-$label" --runs "$RUNS" --category "" \
    --endpoint transcriptions --out results/judge_bench_calib "${kalib[@]}"
  python3 eval/asr_szenen.py --stt "$url" --label "$label" "$@"
}

gemischt() {  # gemischt <label> <port> <szenen-argumente...>
  local label="$1-gemischt-$STAND" url="http://127.0.0.1:$2"; shift 2
  [[ $SATZ == eigene ]] || return 0
  compgen -G "$GEMISCHT/*.wav" >/dev/null || { echo "  gemischte Szenen fehlen ($GEMISCHT), uebersprungen"; return 0; }
  python3 eval/asr_szenen.py --stt "$url" --label "$label" --szenen "$GEMISCHT" "$@"
}

transcribe() {  # transcribe <fassung>
  local fassung="$1" kurz sprache anweisung
  FASSUNG="$fassung" ./serving/run_nemotron_transcribe.sh; warte nemotron-transcribe 8016
  for kurz in wie-gesprochen deutsch; do
    [[ $kurz == deutsch ]] && sprache=German || sprache="as spoken"
    anweisung="Audio transcription. Language: $sprache. Wording: verbatim, including fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
    local args=(--prompt "$anweisung" --chat-kwargs "$OHNE_DENKEN")
    messen "nemotron-3.5-transcribe-$fassung-$kurz" 8016 "${args[@]}" -- "${args[@]}"
    gemischt "nemotron-3.5-transcribe-$fassung-$kurz" 8016 "${args[@]}"
  done
}

lauf() {
  local name container
  name="$1"
  case "$name" in
    rumble)  container=rumble; ./serving/run_rumble.sh; warte $container 8016
             messen rumble-2-flash 8016 --chat-kwargs "$RUMBLE_KWARGS" -- --chat-kwargs "$RUMBLE_KWARGS"
             gemischt rumble-2-flash-auto 8016 --chat-kwargs "$RUMBLE_AUTO" ;;
    transcribe-bf16|transcribe-nvfp4)
             container=nemotron-transcribe; transcribe "${name#transcribe-}" ;;
    whisper) container=whisper-judge; HF_MODELS_DIR="$WHISPER_MODELS_DIR" ./serving/run_whisper_judge.sh; warte $container 8007
             messen whisper-large-v3 8007 --asr-prompt "$VERBATIM" -- ;;
    cohere)  container=cohere-transcribe; ./serving/run_cohere_transcribe.sh; warte $container 8016
             messen cohere-transcribe-2.0 8016 -- --ohne-prompt
             messen cohere-transcribe-2.0-clean 8016 --feld transcript_mode=clean -- --ohne-prompt --feld transcript_mode=clean ;;
    tinyasr) container=tinyasr; ./serving/run_tinyasr.sh; warte $container 8019
             messen tinyasr-fr-de 8019 -- --ohne-prompt ;;
    *)       echo "Unbekannt: $name (rumble, whisper, cohere, tinyasr, transcribe-bf16, transcribe-nvfp4)" >&2; return 1 ;;
  esac
  docker stop "$container" >/dev/null
}

(($#)) || set -- rumble whisper cohere tinyasr transcribe-bf16 transcribe-nvfp4
for m in "$@"; do
  echo "== $m  $(date +%T)"
  lauf "$m"
done
echo "== fertig  $(date +%T)"
