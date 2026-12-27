#!/usr/bin/env bash

set -euo pipefail

if [[ $# -t 2 ]]; then
  echo "Usage $0: <config_path> <run_dir>" >&2
  exit 1
fi

CONFIG_PATH="$1"
RUN_DIR="$2"

export PYTHONPATH=./src

python -m ${{cookiecutter.model_name}}.export_onnx \
  --config "${CONFIG_PATH}" \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --output "${RUN_DIR}/model.onnx" \
  --report "${RUN_DIR}/parity_report.json" \
  --verify-parity

exit 0
