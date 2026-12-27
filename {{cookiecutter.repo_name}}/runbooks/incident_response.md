# Runbook: Training & Serving Incident Response

- **Non-finite loss (`RuntimeError: Non-finite loss detected`):** Inspect 
  `data_manifest.json` for corrupted feature scaling, reduce `training.lr`
  by `0.5x`, and verify `grad_clip_norm` is enabled.
- **ONNX parity failure (`AssertionError` in `export_onnx.py`):** Confirm
  `model.eval()` is active, verify custom `nn.Module` ops map cleanly to
  `onnx.opset_version`, and inspect `max_abs_diff`.
- **Production regression or drift:** Roll serving tracking back to the prior
  signed-off `RUN_ID` bundle (`model.onnx` + `config_resolved.yaml`) and open
  a follow-up investigation issue.
