#!/usr/bin/env bash
# Startet TinyASR (Telegram) als ASR-Server auf Port 8019 — nur CPU, kein --gpus.
#
#   ./run_tinyasr.sh                                   # Paket fr-de, Deutsch
#   PAKET=en-es-it-pt SPRACHE=en ./run_tinyasr.sh
#   THREADS=1 ./run_tinyasr.sh                         # Tempo auf einem Kern
#
# Image: docker build -t spark-tinyasr:v1 -f Dockerfile.tinyasr .
set -euo pipefail

HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
MODEL_DIR="${MODEL_DIR:-TelegramMessenger--TinyASR}"
CONTAINER_NAME="${CONTAINER_NAME:-tinyasr}"
HOST_PORT="${HOST_PORT:-8019}"
IMAGE="${IMAGE:-spark-tinyasr:v1}"
PAKET="${PAKET:-fr-de}"
SPRACHE="${SPRACHE:-de}"
THREADS="${THREADS:-4}"

[[ -f "${HF_MODELS_DIR}/${MODEL_DIR}/models/${PAKET}.tzf.gz" ]] \
  || { echo "Modell fehlt: ${HF_MODELS_DIR}/${MODEL_DIR}/models/${PAKET}.tzf.gz" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' existiert -> wird entfernt."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

docker run -d --name "${CONTAINER_NAME}" \
  -p "${HOST_PORT}:8019" \
  -v "${HF_MODELS_DIR}:/hf_models:ro" \
  -e TINYASR_MODELLE="/hf_models/${MODEL_DIR}/models" \
  -e TINYASR_PAKET="${PAKET}" \
  -e TINYASR_SPRACHE="${SPRACHE}" \
  -e TINYASR_THREADS="${THREADS}" \
  "${IMAGE}"

echo "Gestartet: http://0.0.0.0:${HOST_PORT}  (${PAKET}, ${THREADS} Threads)"
echo "  Logs : docker logs -f ${CONTAINER_NAME}"
