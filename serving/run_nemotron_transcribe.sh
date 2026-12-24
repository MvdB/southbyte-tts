#!/usr/bin/env bash
# Startet Nemotron-3.5-Transcribe als ASR-Server auf Port 8016.
#
#   ./serving/run_nemotron_transcribe.sh                  # volle Genauigkeit, BF16 (67,5 GB)
#   FASSUNG=nvfp4 ./serving/run_nemotron_transcribe.sh    # NVFP4 (21,6 GB), nur Blackwell
#
# Startwerte aus der Modellkarte (Abschnitt "Start the Server"); ein Rezept auf
# recipes.vllm.ai gibt es nicht (Stand 23.12.2026). Abweichungen: Speicheranteil,
# 4 parallele Anfragen und Aufnahmen bis 10 Minuten, weil einzeln gemessen wird
# und sich der GB10 den Speicher mit dem Rest der Maschine teilt.
#
# Das Image ist vLLM 0.33.0 mit NeMo Speech; nur damit kommen Wortzeiten und
# Sprechersegmente. Gebaut wird es aus dem Branch nemotron-3.5-transcribe von
# southbyte-transkript (transcribe/Dockerfile).
#
# Angesprochen wird chat/completions mit der Anweisung aus der Karte und
#   --chat-kwargs '{"enable_thinking": false}'
# Nur dort laesst sich die Sprache vorgeben ("Language: German" statt "as
# spoken"); /v1/audio/transcriptions ignoriert language und prompt.
# Die Vorgabe behebt den Wechsel ins Englische bei deutschen Saetzen mit
# Anglizismen, ist aber nichts fuer gemischte Aufnahmen: BF16 liess damit am
# 23.12.2026 in einer von zwei Szenen alle englischen Beitraege weg.
#
# Kein --load-format fastsafetensors: Das legt eine ganze Datei auf die GPU, und
# BF16 besteht aus einer einzigen. Das waere kurz der doppelte Speicher.
set -euo pipefail

FASSUNG="${FASSUNG:-bf16}"
HF_MODELS_DIR="${HF_MODELS_DIR:-$HOME/hf_models}"
CONTAINER_NAME="${CONTAINER_NAME:-nemotron-transcribe}"
HOST_PORT="${HOST_PORT:-8016}"
IMAGE="${IMAGE:-southbyte-transkript-transcribe:lokal}"

case "$FASSUNG" in
  bf16)  MODEL_DIR="${MODEL_DIR:-nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B}"
         GPU_UTIL="${GPU_UTIL:-0.65}"; EIGEN=() ;;
  nvfp4) MODEL_DIR="${MODEL_DIR:-nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4}"
         GPU_UTIL="${GPU_UTIL:-0.35}"; EIGEN=(--kv-cache-dtype fp8) ;;
  *)     echo "FASSUNG muss bf16 oder nvfp4 sein, nicht '$FASSUNG'" >&2; exit 1 ;;
esac
MODELL="${HF_MODELS_DIR}/${MODEL_DIR}"

[[ -f "$MODELL/config.json" ]] && compgen -G "$MODELL/*.safetensors" >/dev/null \
  || { echo "Modell fehlt oder ist unvollstaendig: $MODELL" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Image fehlt: $IMAGE (Herkunft siehe Kopf)" >&2; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container '${CONTAINER_NAME}' existiert -> wird entfernt."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

# Ein voller Seitencache laesst CUDA auf dem GB10 scheitern, obwohl genug Speicher
# da waere; darum die Gewichte vorher hinauswerfen. Passt das Modell trotzdem
# nicht mit 12 GB Reserve, gar nicht erst starten: Geht der Speicher unter der
# GPU aus, haengt die ganze Maschine.
python3 - "$MODELL" "$GPU_UTIL" <<'PY'
import os, sys
from pathlib import Path
for p in Path(sys.argv[1]).glob("*.safetensors"):
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
mem = {z.split(":")[0]: int(z.split()[1]) / 1048576 for z in open("/proc/meminfo")}
bedarf = float(sys.argv[2]) * mem["MemTotal"] + 12
print(f"Speicher: {mem['MemAvailable']:.0f} GB verfuegbar, {mem['MemFree']:.0f} GB frei, Bedarf {bedarf:.0f} GB")
if mem["MemAvailable"] < bedarf:
    sys.exit("Zu wenig Speicher — andere Modelle zuerst stoppen.")
PY

# Das Image laeuft als eigener Nutzer; die Gruppe gibt ihm Leserecht am Modellspeicher.
docker run -d --name "${CONTAINER_NAME}" \
  --gpus all --shm-size 8g --group-add "$(stat -c %g "$HF_MODELS_DIR")" \
  -p "${HOST_PORT}:${HOST_PORT}" \
  -v "${HF_MODELS_DIR}:/hf_models:ro" \
  --entrypoint vllm \
  "${IMAGE}" serve "/hf_models/${MODEL_DIR}" \
  --served-model-name "nemotron-3.5-transcribe-${FASSUNG}" transcribe --port "${HOST_PORT}" \
  --trust-remote-code --dtype bfloat16 "${EIGEN[@]}" --gpu-memory-utilization "${GPU_UTIL}" \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":9600000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
  --reasoning-parser nemotron_v3 --trust-request-mm-kwargs \
  --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware

echo "Gestartet: http://0.0.0.0:${HOST_PORT}"
echo "  Logs : docker logs -f ${CONTAINER_NAME}"
