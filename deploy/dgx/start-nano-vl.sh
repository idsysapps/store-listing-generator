#!/usr/bin/env bash
# Boot Nano-VL inside the vllm-gb10 image. The C-RADIO vision tower imports
# timm and open_clip, which are not in the base image.
set -euo pipefail
pip install -q timm open_clip_torch
exec vllm serve nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1-FP4-QAD \
  --host=0.0.0.0 \
  --port=8003 \
  --gpu-memory-utilization=0.15 \
  --max-model-len=8192 \
  --max-num-seqs=2 \
  --trust-remote-code \
  --enable-prefix-caching \
  --served-model-name qwen_vl_ocr \
  --limit-mm-per-prompt "{\"image\":1,\"video\":0}" \
  --enforce-eager
