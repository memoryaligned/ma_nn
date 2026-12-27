# Evaluation Summary: `${{cookiecutter.model_name}}` (`v1.0.0`)

- **Run Bundle:** `v1_0_2027123123T200000Z_a1b2c3d`
- **Decision Threshold:** `0.42`
- **Holdout Metrics: ** ROC-AUC `0.885` | PR-AUC `0.589` | 
  Precision `0.596` | Recall: `0.785` | Brier `0.061`
- **ONNX Parity:** Verfied (`opset 17`, max abs diff '`< 1e-5`
  across batch sizes `1`, `16`, `64`)
- **Release Decision:** Approved for `10%` canary deployment
  with daily drift monitoring.
