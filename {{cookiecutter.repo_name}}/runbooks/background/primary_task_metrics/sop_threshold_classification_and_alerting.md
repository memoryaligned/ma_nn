# SOP Threshold Classfiication and Alerting (F1)

Quick Metric Selection Guide

| Metric         | Use When                                                          | Blind Spot to Guard Against                                                                 |
|----------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| PR-AUC/ROC-AUC | Imbalanced binary classification, anomaly detection, risk scoring | Ignores threshold calibration; ROC-AUC looks overly optimistic on rare positives            |
| RMSE           | Continuous regression, amount/latency/demand forecasting          | Heavily skewed by extreme outliers; hides systematic bias on small magnitude items          |
| F1 Score       | Discrete pass/fail decisions, multi-class tagging, alerting       | Sensitive to threshold choice; hides whether errors are false positives vs. false negatives |
| IoU (Jaccard)  | Segmentation, bounding-box/span overlap, anomaly localization     | Over-rewards large regions; misses small-object failures in dataset averages                |

## Metadata

Purpose: Validate discrete decision rules where both missed detections and
false alarms carry cost.

Owner: Model author / PR reviewer.

## 1. Lock the baseline contract

- Freeze the decision threshold on a separate calibration/validation fold --
  never tune the threshold on the final test slice. Report Macro-F1 (if
  rare cases matter) or Binary/Micro-F1 (of volume-weighted).

## 2. Run required slices

- Overall: F1 plus explicit Precision and Recall (never log F1 alone).
- Rare / fine-grained slice: Per-class F1 on the smallest 1-3 classes or
  critical edge cohorts.
- Stress slice: Re-score at the locked threshold on noisy/missing inputs to
  catch threshold fragility.

## 3. Apply Keep / Reject gates

- Promote: $ΔF1 >= +0.005$, neither Precision nor Recall drops by more than
  $0.01$ without explicit product sign-off, and no critical class collapses.
- Reject / Investigate: F1 gains come solely from threshold shifting on
  validation rather than better underlying ranking (cross-check PR-AUC).

## 4. PR Checklist

- Log locked threshold, F1, Precision, Recall, worst-class F1, and alert-rate
change ($%predicted positive$).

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
