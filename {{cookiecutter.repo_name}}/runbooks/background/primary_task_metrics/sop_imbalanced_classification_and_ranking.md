# SOP: Imbalanced Classification and Ranking (PR-AUC/ROC-AUC)

NOTE: Precision@K is the fraction of the top K highest-scored items returned
by a model that are actually relevant (true positives):
$$\text{Precision@K} = \frac{\text{Number of relevant items in the top } K}{K}$$

In plain terms: if your model ranks 10,000 items by risk/anomaly/relevance score
and you only inspect, review, or act on the top K of them, Precision@K tells you
what share of that reviewed batch is real.

Quick Metric Selection Guide

| Metric         | Use When                                                          | Blind Spot to Guard Against                                                                 |
|----------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| PR-AUC/ROC-AUC | Imbalanced binary classification, anomaly detection, risk scoring | Ignores threshold calibration; ROC-AUC looks overly optimistic on rare positives            |
| RMSE           | Continuous regression, amount/latency/demand forecasting          | Heavily skewed by extreme outliers; hides systematic bias on small magnitude items          |
| F1 Score       | Discrete pass/fail decisions, multi-class tagging, alerting       | Sensitive to threshold choice; hides whether errors are false positives vs. false negatives |
| IoU (Jaccard)  | Segmentation, bounding-box/span overlap, anomaly localization     | Over-rewards large regions; misses small-object failures in dataset averages                |

## Metadata

Purpose: Validate model, feature or skip/architecture changes where positive
cases are rare or scores drive downstream raking.

Owner: Model author / PR reviewer.

## 1. Lock the Baseline contract

- Freeze validation split, class prevalence, seeds (2+ for merge), and record
  both PR-AUC (primary when prevalence < 10%) and ROC-AUC (secondary raking
  check).

## 2. Run required slices

- Overall: Full validation PR-AUC and ROC-AUC.
- Rare / fine-grained slice: Lowest support cohorts, minority subgroups, or
  top-1% / top-5% precision@K.
- Stress slice: Missingness-heavy and extreme-outliser rows; verify $score$
  distribution doesn't collapse to a constant.

## 3. Apply Kepp / Reject gates:

- Promote: $ΔPR-AUC >= +0.003$ (or parity if simplifying), $ΔROC-AUC >= +0.002,
  no rare-slice drop > $0.005$, $p95 latency <= 1.10x$ baseline.
- Reject / Investigate: ROC-AUC rises while PR-AUC drops (signals worse
  precision at the top of the queue).

## 4. PR Checklist

- Log $config_hash$, prevalence, PR-AUC, ROC-AUC, precision@K, and $p95$
  latency/VRAM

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
