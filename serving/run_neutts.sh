#!/usr/bin/env bash
# Startet NeuTTS Mini 1 (Neuphonic) auf dem DGX Spark.
#
# Laeuft auf der CPU, kein --gpus. Eingebaute deutsche Stimmen: jonas, lena,
# felix. Aus VOICES_DIR kommt jede <name>.wav mit <name>.txt als Klon dazu.
#
# Vor dem Start werden die drei Modelldateien gegen SHA256SUMS geprueft: ein
# abgebrochener Sync liesse sich sonst erst am Rauschen erkennen.
#
#   ./run_neutts.sh
#   THREADS=4 ./run_neutts.sh
set -euo pipefail
cd "$(dirname "$0")"

HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
MODEL_DIR="${MODEL_DIR:-neuphonic--neutts-mini-1}"
VOICES_DIR="${VOICES_DIR:-$PWD/../voices}"
CONTAINER_NAME="${CONTAINER_NAME:-neutts-tts}"
HOST_PORT="${HOST_PORT:-8022}"
IMAGE="${IMAGE:-spark-neutts:v1}"
THREADS="${THREADS:-0}"

MODELL="${HF_MODELS_DIR}/${MODEL_DIR}"
[[ -f "${MODELL}/SHA256SUMS" ]] || { echo "Modell fehlt: ${MODELL}" >&2; exit 1; }
SUMMEN="$(grep -E '\.gguf$' "${MODELL}/SHA256SUMS")"
[[ "$(wc -l <<<"${SUMMEN}")" -eq 3 ]] || { echo "SHA256SUMS nennt nicht drei GGUF-Dateien" >&2; exit 1; }
(cd "${MODELL}" && sha256sum --check --quiet <<<"${SUMMEN}") || { echo "Modell unvollstaendig: ${MODELL}" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' existiert -> wird entfernt."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

docker run -d --name "${CONTAINER_NAME}" \
  -p "${HOST_PORT}:8022" \
  -v "${HF_MODELS_DIR}:/hf_models:ro" \
  -v "$(realpath "${VOICES_DIR}"):/voices:ro" \
  -e NEUTTS_MODEL="/hf_models/${MODEL_DIR}" \
  -e NEUTTS_THREADS="${THREADS}" \
  "${IMAGE}"

echo "Gestartet: http://0.0.0.0:${HOST_PORT}  (${MODEL_DIR})"
