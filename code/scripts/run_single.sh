#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <config.yaml> <out_dir>" >&2
  exit 1
fi

CFG="$1"
OUT="$2"
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
python -m lscd.t1t2 --config "$CFG" --out "$OUT"
