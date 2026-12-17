#!/usr/bin/env bash
# Qwen3-14B 四卡张量并行。思考模式在请求里单独关掉。
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
# 直接调用 sglang 可执行文件时，conda 环境的 bin 不在 PATH 里，JIT 编译会找不到 ninja。
# 系统默认 nvcc 是 CUDA 12.0，不认识 RTX 5090 的 compute_120f，改用环境里的 CUDA 13.3。
export CUDA_HOME=/home/lihaoran/miniconda3/envs/sglang_pc/lib/python3.11/site-packages/nvidia/cu13
export PATH="/home/lihaoran/miniconda3/envs/sglang_pc/bin:${CUDA_HOME}/bin:${PATH}"
# sglang 的 CUDA 13 动态库不在默认搜索路径里，四卡启动前补上。
SGLANG_SITE=/home/lihaoran/miniconda3/envs/sglang_pc/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SGLANG_SITE}/nvidia/cu13/lib:${SGLANG_SITE}/torch/lib:${LD_LIBRARY_PATH:-}"
exec /home/lihaoran/miniconda3/envs/sglang_pc/bin/sglang serve \
  --model-path /data/model/Qwen3-14B \
  --served-model-name qwen3-14b \
  --tp-size 4 \
  --host 127.0.0.1 \
  --port 30000 \
  --dtype bfloat16 \
  --context-length 4096 \
  --mem-fraction-static 0.85 \
  --reasoning-parser qwen3 \
  --attention-backend triton \
  --sampling-backend pytorch \
  --disable-cuda-graph
