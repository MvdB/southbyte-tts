#!/usr/bin/env bash
# Startet Cohere Transcribe 2.0 als ASR-Server auf Port 8016.
#
# Image und Umgebungsvariablen stammen aus der Modellkarte; ein Rezept auf
# recipes.vllm.ai gibt es nicht (Stand 23.12.2026). Die Durchsatz-Schalter der
# Karte (1024 Sequenzen, eigene Kernel- und Graphen-Einstellungen) bleiben weg,
# wie die Karte es fuer den Normalbetrieb erlaubt: Gemessen wird einzeln.
#
# Das Image der Karte ist noetig, sobald Wortzeiten gebraucht werden. Der
# vLLM-Hauptzweig kann das Modell seit dem 09.12.2026 (vllm#73094), aber ohne
# Wortzeiten.
#
# Eigene Felder an /v1/audio/transcriptions:
#   transcript_mode=verbatim|clean   Vorgabe verbatim; clean laesst Fuellwoerter weg
#   timestamp_granularities[]=word   zusammen mit response_format=verbose_json
set -euo pipefail

HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
MODEL_DIR="${MODEL_DIR:-CohereLabs--cohere-transcribe-2.0-vllm}"
CONTAINER_NAME="${CONTAINER_NAME:-cohere-transcribe}"
HOST_PORT="${HOST_PORT:-8016}"
IMAGE="${IMAGE:-vllm/vllm-openai:cohere-asr-v2}"
GPU_UTIL="${GPU_UTIL:-0.20}"

[[ -f "${HF_MODELS_DIR}/${MODEL_DIR}/config.json" ]] || { echo "Modell fehlt: ${HF_MODELS_DIR}/${MODEL_DIR}" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' existiert -> wird entfernt."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

docker run -d --name "${CONTAINER_NAME}" \
  --gpus all --ipc host \
  -p "${HOST_PORT}:${HOST_PORT}" \
  -v "${HF_MODELS_DIR}:/hf_models:ro" \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  "${IMAGE}" "/hf_models/${MODEL_DIR}" \
  --served-model-name cohere-transcribe-2.0 --port "${HOST_PORT}" \
  --trust-remote-code \
  --gpu-memory-utilization "${GPU_UTIL}" --max-num-seqs 16

echo "Gestartet: http://0.0.0.0:${HOST_PORT}"
echo "  Logs : docker logs -f ${CONTAINER_NAME}"
