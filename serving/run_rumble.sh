#!/usr/bin/env bash
# Startet Reson8/Rumble-2-Flash als ASR-Server auf Port 8016 — Vergleichswert
# fuer neue STT-Kandidaten und die Erkennung im Produkt southbyte-transkript.
#
# Woertlich und auf Deutsch antwortet das Modell nur ueber chat/completions mit
# chat_template_kwargs; /v1/audio/transcriptions ignoriert language=de und
# liefert Ziffern samt Vorspann. In den Messskripten deshalb:
#   --chat-kwargs '{"language": "German", "digits": false}'
set -euo pipefail

HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
MODEL_DIR="${MODEL_DIR:-Reson8--Rumble-2-Flash}"
CONTAINER_NAME="${CONTAINER_NAME:-rumble}"
HOST_PORT="${HOST_PORT:-8016}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.33.0}"
GPU_UTIL="${GPU_UTIL:-0.15}"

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
  "${IMAGE}" "/hf_models/${MODEL_DIR}" \
  --served-model-name rumble-2-flash --port "${HOST_PORT}" \
  --max-model-len 4096 --gpu-memory-utilization "${GPU_UTIL}"

echo "Gestartet: http://0.0.0.0:${HOST_PORT}"
echo "  Logs : docker logs -f ${CONTAINER_NAME}"
