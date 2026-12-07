#!/usr/bin/env bash
# Temporarily swap the DGX vLLM weights for a bake-off candidate, then restore.
# Intended to run on dgx-static inside /opt/trtllm.
set -euo pipefail

COMPOSE_DIR="${COMPOSE_DIR:-/opt/trtllm}"
COMPOSE_FILE="${COMPOSE_DIR}/docker-compose.yml"
BACKUP_FILE="${COMPOSE_DIR}/docker-compose.yml.bak-bakeoff"
MODE="${1:-}"

usage() {
  echo "Usage: $0 {baseline|nano-vl|nano-vl-bf16|lightning|status}" >&2
  exit 2
}

[[ -n "$MODE" ]] || usage
cd "$COMPOSE_DIR"

backup_once() {
  if [[ ! -f "$BACKUP_FILE" ]]; then
    sudo cp -a "$COMPOSE_FILE" "$BACKUP_FILE"
    echo "Backed up compose to $BACKUP_FILE"
  fi
}

restart_vllm() {
  set -a
  # shellcheck disable=SC1091
  source "${COMPOSE_DIR}/.env"
  set +a
  sudo -E docker compose up -d --force-recreate --no-deps vllm
  echo "Waiting for vLLM health on :8003 ..."
  local i
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8003/health >/dev/null; then
      echo "vLLM healthy after $((i * 10))s"
      curl -sf http://127.0.0.1:9000/v1/models || curl -sf http://127.0.0.1:8003/v1/models || true
      echo
      return 0
    fi
    if (( i % 6 == 0 )); then
      echo "  still waiting... (${i}/180) last log:"
      sudo docker logs vllm --tail 5 2>&1 | tail -5 || true
    fi
    sleep 10
  done
  echo "Timed out waiting for vLLM" >&2
  sudo docker logs vllm --tail 120 >&2 || true
  return 1
}

write_candidate_compose() {
  local model="$1"
  local extra_flags="$2"
  sudo tee "$COMPOSE_FILE" >/dev/null <<EOF
services:
  vllm:
    image: ghcr.io/timothystewart6/vllm-gb10:v0.31.0-gb10.1
    container_name: vllm
    restart: unless-stopped
    ipc: host
    network_mode: host
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - hf-cache:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=\${HUGGING_FACE_HUB_TOKEN}
      - HF_TOKEN=\${HUGGING_FACE_HUB_TOKEN}
      - SAFETENSORS_FAST_GPU=1
    command:
      - "vllm"
      - "serve"
      - "${model}"
      - "--host=0.0.0.0"
      - "--port=8003"
      - "--gpu-memory-utilization=0.30"
      - "--max-model-len=8192"
      - "--max-num-seqs=2"
      - "--trust-remote-code"
      - "--enable-prefix-caching"
      - "--served-model-name"
      - "qwen38_briefs"
      - "qwen_vl_ocr"
${extra_flags}
      - "--enforce-eager"
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:8003/health"]
      interval: 30s
      timeout: 10s
      retries: 60
      start_period: 900s

  comfyui:
    image: comfyui-spark:latest
    container_name: comfyui
    restart: unless-stopped
    init: true
    stop_signal: SIGINT
    stop_grace_period: 30s
    ipc: host
    network_mode: host
    security_opt:
      - seccomp:unconfined
    ulimits:
      memlock: -1
      stack: 67108864
    depends_on:
      vllm:
        condition: service_healthy
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - \${COMFYUI_DATA_PATH:-/opt/comfyui-data}:/data
    environment:
      - HF_TOKEN=\${HUGGING_FACE_HUB_TOKEN}
      - COMFYUI_ARGS=--disable-pinned-memory --use-pytorch-cross-attention --bf16-unet --bf16-vae --bf16-text-enc
      - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      - PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu130
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:8188/system_stats"]
      interval: 30s
      timeout: 10s
      retries: 30
      start_period: 300s

  openai-proxy:
    image: python:3.12-slim
    container_name: vllm-proxy
    restart: unless-stopped
    network_mode: host
    depends_on:
      vllm:
        condition: service_healthy
    volumes:
      - ./openai-proxy.py:/app/proxy.py:ro
    command: ["python3", "/app/proxy.py"]

volumes:
  hf-cache:
EOF
}

case "$MODE" in
  baseline)
    backup_once
    if [[ -f "$BACKUP_FILE" ]]; then
      sudo cp -a "$BACKUP_FILE" "$COMPOSE_FILE"
      echo "Restored $BACKUP_FILE -> $COMPOSE_FILE"
    else
      echo "No bake-off backup found; refusing to invent baseline compose" >&2
      exit 1
    fi
    restart_vllm
    ;;
  nano-vl)
    backup_once
    write_candidate_compose \
      "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1-FP4-QAD" \
      '      - "--limit-mm-per-prompt={\"image\":1,\"video\":0}"'
    restart_vllm
    ;;
  nano-vl-bf16)
    backup_once
    write_candidate_compose \
      "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1" \
      '      - "--limit-mm-per-prompt={\"image\":1,\"video\":0}"'
    restart_vllm
    ;;
  lightning)
    backup_once
    write_candidate_compose \
      "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4" \
      '      - "--kv-cache-dtype=fp8_e4m3"'
    restart_vllm
    ;;
  status)
    docker ps --format 'table {{.Names}}\t{{.Status}}'
    curl -sf http://127.0.0.1:9000/v1/models || true
    echo
    ;;
  *)
    usage
    ;;
esac
