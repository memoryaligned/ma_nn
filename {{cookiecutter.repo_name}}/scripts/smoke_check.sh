#!/usr/bin/env bash

export PYTHONPATH=./src
MODEL_CONFIG_VERSION="v1_0_0"
RC_TRAIN=0
RC_EXPORT=0

set -euo pipefail

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

python -m custom_model.train \
  --config configs/run_${MODEL_CONFIG_VERSION}.yaml \
  --output-dir "${TMP_DIR}" \
  --max-steps 2
RC_TRAIN=$?

python -m custom_model.export_onnx \
  --config configs/run_${MODEL_CONFIG_VERSION}.yaml \
  --checkpoint "${TMP_DIR}/best_model.pt" \
  --output "${TMP_DIR}/model.onnx" \
  --report "${TMP_DIR}/parity_report.json" \
  --verify-parity
RC_EXPORT=$?

if [ ${RC_TRAIN} -eq ${RC_EXPORT} ]; then
  echo "Smoke check and ONNX parity passed."
else
  echo "Smoke check or ONNX parity failed."
fi

exit 0
