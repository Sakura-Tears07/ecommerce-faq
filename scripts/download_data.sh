#!/usr/bin/env bash
# 下载魔搭「电商客服_单轮对话」。这不是淘宝官方 ECD 语料。
# 先写到临时文件，校验 sha256 后再替换，避免中断留下的半截文件被当成完整数据。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/raw"
mkdir -p "$DEST"
BASE="https://www.modelscope.cn/datasets/modelscope_mp_677764216/E_commerce_Customer_Service/resolve/master"
declare -A SHA=(
  [train_clean_v2_small.jsonl]=a0ce1e41393ec574034fbe3a0b3f1d853252e19adf0abd07d814040ca4a378bb
  [dev_clean_v2.jsonl]=202e45eed3e53e0f8bfcca8283e5183e3b7119bdd433a9b2158f25eaac3d427c
  [test_clean_v2.jsonl]=638a12ee5b09822386cdd5618c3f0cad4f2908d3f642ae7db7dff81d1c41a044
)
for name in train_clean_v2_small.jsonl dev_clean_v2.jsonl test_clean_v2.jsonl; do
  expected="${SHA[$name]}"
  if [[ -s "$DEST/$name" ]] && echo "$expected  $DEST/$name" | sha256sum -c - >/dev/null 2>&1; then
    echo "ok $name"
    continue
  fi
  tmp="$(mktemp "$DEST/$name.XXXXXX")"
  echo "download $name"
  curl -fL --retry 3 -o "$tmp" "$BASE/$name"
  if ! echo "$expected  $tmp" | sha256sum -c -; then
    rm -f "$tmp"
    echo "checksum failed: $name" >&2
    exit 1
  fi
  mv "$tmp" "$DEST/$name"
done
ls -lh "$DEST"
