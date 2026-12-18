#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for cfg in configs/table3/*/*/*.yaml; do
  rel="${cfg#configs/}"
  out="../outputs/table3/${rel%.yaml}"
  mkdir -p "$out"
  echo "[train] $cfg -> $out"
  python -m lscd.t1t2 --config "$cfg" --out "$out"
done
