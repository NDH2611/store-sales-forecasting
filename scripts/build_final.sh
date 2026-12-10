#!/usr/bin/env bash
# Tái tạo outputs/final_dirs3.csv (LB 0.36781) qua 3 giai đoạn lb_calibration
# từ artifact cố định base_03690.csv và đối chiếu cả 3 giai đoạn (max |diff| log1p < 1e-9).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$ROOT_DIR/outputs"
(
  cd "$ROOT_DIR/hybrid_v2/lb_calibration"
  "$PYTHON_BIN" pipeline.py --out "$ROOT_DIR/outputs/final_dirs3.csv" --check
)
