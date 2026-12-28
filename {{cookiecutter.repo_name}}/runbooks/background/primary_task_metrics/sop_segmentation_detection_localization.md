# SOP Segmentation Detection & Localization (IoU)

Quick Metric Selection Guide

| Metric         | Use When                                                          | Blind Spot to Guard Against                                                                 |
|----------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| PR-AUC/ROC-AUC | Imbalanced binary classification, anomaly detection, risk scoring | Ignores threshold calibration; ROC-AUC looks overly optimistic on rare positives            |
| RMSE           | Continuous regression, amount/latency/demand forecasting          | Heavily skewed by extreme outliers; hides systematic bias on small magnitude items          |
| F1 Score       | Discrete pass/fail decisions, multi-class tagging, alerting       | Sensitive to threshold choice; hides whether errors are false positives vs. false negatives |
| IoU (Jaccard)  | Segmentation, bounding-box/span overlap, anomaly localization     | Over-rewards large regions; misses small-object failures in dataset averages                |

## Metadata

Purpose: Verify spatial, temporal, or span overlap quality without letting
large easy regions mask small-target misses.

Owner: Model author / PR reviewer.

## 1. Lock the baseline contract

- Freeze mask/box resolution, post-processing (NMS/thresholding), and compute
  Mean IoU (mIoU) across classes/items.

## 2. Run required slices

- Overall: mIoU across all samples
- Rare / fine-grained slice: Small-target IoU (bottom 20% by area/length) and
  boundary-only IoU (to catch over-smoothing from deep stacks or aggressive
  downsampling).
- Stress slice: Cluttered, occluded, or noisy inputs; run branch-muted eval
  ($scale = 0.0$) if using multi-scale/U-Net skips to verify no branch 
  interference.

## 3. Apply Keep / Reject gates

- Promote $ΔIoU >= +0.005, small-target IoU does not drop > $0.005$, and $peak
  VRAM <= 1.15x$ baseline.
- Reject / Investigate: Overall mIoU improves while small-target or boundary
  IoU drops (classic sign of over-smoothing or misaligned stride/projection
  shortcuts).

## 4. PR Checklist

- Log mIoU, small-target IoU, boundary IoU, post-processing patterns, $p95$
  latency, and peak VRAM.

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
