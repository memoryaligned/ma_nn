# SOP: Regression and Forecasting (RMSE)

Quick Metric Selection Guide

| Metric         | Use When                                                          | Blind Spot to Guard Against                                                                 |
|----------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| PR-AUC/ROC-AUC | Imbalanced binary classification, anomaly detection, risk scoring | Ignores threshold calibration; ROC-AUC looks overly optimistic on rare positives            |
| RMSE           | Continuous regression, amount/latency/demand forecasting          | Heavily skewed by extreme outliers; hides systematic bias on small magnitude items          |
| F1 Score       | Discrete pass/fail decisions, multi-class tagging, alerting       | Sensitive to threshold choice; hides whether errors are false positives vs. false negatives |
| IoU (Jaccard)  | Segmentation, bounding-box/span overlap, anomaly localization     | Over-rewards large regions; misses small-object failures in dataset averages                |

## Metadata

Purpose: Guard continuous predictions against error spikes and tail blowups.

Onwer: Model author / PR reviewer.

## 1. Lock the baseline contract

- Freeze train/val split (time-ordered for forecasts), target units, and
  scaling/inverse-transform logic. Compute RMSE in the original business unit,
  never only on standardized targets.

## 2 Run required slices

- Overall: Full validation RMSE alongside MAE (to detect outlier-driven
  inflation).
- Rare /fine-grained slice: High-value/extreme-tail bin (top 5% of true
  target) and low-magnitude bin (bottom 20%).
- Stress slice: Perturbed inputs (missing covariates, 5x outlier spikes)
  and check whether RMSE explodes relative to MAE.

## 3 Apply Keep / Reject gates

- Promote: $ΔRMSE <= -1.0%$ relative to baseline (lower is better),
  $ΔMAE <= +0.5%$, and top-tail bin does not regress.
- Reject / Investigate: RMSE improves only because predictions shrunk toward
  the mean (check variance ratio $std(pred) / std(true)$).

## 4 PR checklist

Log unit-space RMSE, MAE, bias ($mean(pred - true))$, tail-bin RMSE, and $p95$
latency/VRAM.

| ID                 | Variant                                                          | Purpose                                 |
+--------------------+------------------------------------------------------------------+-----------------------------------------+
| AO (Baseline)      | Current prod or simplest plain residual ($x + F(x)$)             | Reference ceiling/floor                 |
| A1 (Target)        | Proposed skip / fusion / gating block                            | Primary hypothesis test                 |
| A2 (Mechanism off) | A1 with gate removed/forzen or dense concat swapped to plain add | Isolates which part helped              |
| A3 (Branch mute)   | A1 checkpoint evaluated with new branch zeroed ($scale = 0.0$)   | Detects branch interference & reliance  |
| A4 (Stress eval)   | A0 & A1 evaluated on noisy/missing/outlier slices                | Checks outlier sensitivity & robustness |

### Decision & Sign-Off Rules

- Promote (A1): Passes overall, rare-slice, stress, and latency/VRAM gates (or
  beats A0 on systems while holding quality).
- Simplify (A0 or A2): A1 ties A0 on quality but adds VRAM, latency, or gate
  complexity.
- Reject / Quarantine: Regresses rare/fine-grained slices beyond tolerance or
  shows unmitigated branch interference; attach the ablation table to the PR/
  Issue before closing.
