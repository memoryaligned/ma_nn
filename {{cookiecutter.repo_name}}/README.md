# {{cookiecutter.project_name}} for {{cookiecutter.model_name}}

Reproducible PyTorch training, evaluation and ONNX export pipeline.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pytest
bash scripts/smoke_check.sh
```

## Project Organization

<pre>
|-- LICENSE
|-- Makefile
|-- README.md
|-- pyproject.toml
|-- requirements.lock            <- pinned dependencies (run/train/export)
|-- configs/                     
|   |-- base.yml
|   |-- run_v1_0_0.yaml          <- deterministic runtime (seeds, opset, thresholds)
|-- runbooks/
|   |-- baseline/                <- baseline docs for building custom NN
|       |-- skip                 <- manage activation memory by merging tensors
|   |-- train_and_verify.md      <- reproduce training, ONNX export and signoff
    |-- incident_response.md     <- rollback, drift triage, OOM/NaN recovery
|-- docs/
|   |-- eval_v1_0_0.md           <- stakeholder evaluation reports and architecture notes
|-- scripts/
|   |-- smoke_check.sh           <- fast dry-run/schema/parity checks
|   |-- export_onnx.sh           <- wrapper for reproducible ONNX export + parity
|   |-- train_model.sh           <- train the model and save the artifacts
|-- src/
|   |-- MODEL_NAME/
|       |-- __init__.py
|       |-- model.py             <- custom nn.Module subclasses and blocks
|       |-- data.py              <- dataset dataloader, seeding and split
|       |-- train.py             <- training loop, deterministic setup with logging
|       |-- evaluate.py          <- metrics, calibration and slice evaluation
|       |-- export_onnx.py       <- checkpoint loading, ONNX export and ORT parity
|-- tests/
|   |-- test_model_shapes.py     <- forward/backward shape and gradient checks
|   |-- test_export_parity.py    <- numerical parity between PyTorch and ONNX
|-- artifacts/                   <- (gitignore) backed by DVC or object storage
|-- storage/
|   |-- data_manifests/          <- dataset snapshot IDs and split checksums
|   |-- runs/
|       |-- v1_0_0_GITHASH/
|           |-- config_resolved.yaml
|           |-- data_manifest.json
|           |-- git_sha.txt
|           |-- run.log
|           |-- metrics.json
|           |-- best_model.pt
|           |-- model.onnx
|           |-- parity_report.json
</pre>
