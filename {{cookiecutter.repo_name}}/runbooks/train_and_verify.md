# Runbook: Train, Export ONNX, and Verify Release Bundle

1. Checkout target commit and confirm clean workspace (`git status --short`).
2. Activate `.venv` and install exact dependencies (`pip install -r requirements.lock`).
3. Run unit tests and smoke check:
   `pytest && bash scripts/smoke_check.sh`
4. Execute full deterministic run:
NOTE: scripts/train_model.sh

```bash
SHORT_SHA="$(git rev-parse --short HEAD)"
RUN_ID="v1_0_0_$(date -u +\%Y\%m\%dT\%H\%M\%SZ)_${SHORT_SHA}"
OUT_DIR="artifacts/runs/${RUN_ID}"
mkdir -p "${OUT_DIR}"

CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m custom_model.train \
  --config configs/run_v1_0_0.yaml \
  --output-dir "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/run.log"

bash scripts/export_onnx.sh configs/run_v1_0_0.yaml "${OUT_DIR}"
```

## Verfication Step for Training

NOTE: verify all bundle artifacts exist in ${OUT_DIR} before updating
docs/eval_v1_0_0.md:

- data_manifest.json 
- config_resolved.yaml
- best_model.pt
- run.log
- git_sha.txt
- metrics.json

## Verification Step for Onnx Model Export

NOTE: verify the following additional bundles when exporting the model
in onnx format:

- model.onnx.data
- model.onnx
- parity_report.json 
