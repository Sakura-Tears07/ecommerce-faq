#!/usr/bin/env bash
# 下载魔搭「电商客服_单轮对话」。这不是淘宝官方 ECD 语料。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/raw"
mkdir -p "$DEST"
BASE="https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service/resolve/master"
for name in train_clean_v2_small.jsonl dev_clean_v2.jsonl test_clean_v2.jsonl; do
  if [[ ! -s "$DEST/$name" ]]; then
    echo "download $name"
    curl -fL --retry 3 -o "$DEST/$name" "$BASE/$name"
  else
    echo "exists $name"
  fi
done
ls -lh "$DEST"
