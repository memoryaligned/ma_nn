#!/bin/bash

MODEL_VERSION=v1_0_0

SHORT_SHA=$(git rev-parse --short HEAD 2> /dev/null)
if [ $? -ne 0 ]; then
  SHORT_SHA='latest'
fi
RUN_ID="${MODEL_VERSION}_$(date -u +\%Y\%m\%dT\%H\%M\%SZ)_${SHORT_SHA}"
OUT_DIR="artifacts/runs/${RUN_ID}"

export PYTHONPATH=./src

mkdir -p "${OUT_DIR}"

CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m custom_model.train \
  --config configs/run_${MODEL_VERSION}.yaml \
  --output-dir "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/run.log"

exit $?
