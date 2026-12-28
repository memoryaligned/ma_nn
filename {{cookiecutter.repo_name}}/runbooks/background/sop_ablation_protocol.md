# SOP: Ablation Protocol

This SOP defines a repeatable ablation protocol for validating PyTorch
architecture changes -- especially skip connectxions (plain residual,
dense concat, gated skip, multi-scale fusion) -- before merge or
promotion. Every candidate must pass four gates on fixed splits and
seeds:

 - overall quality,
 - rare/fine-grained slice quality,
 - stress/inference checks, and
 - serving budgets (p95 latency + peak VRAM). If a skip variant does
 not beat the baseline without regressing tail slices or blowing
 hardware budgets, keep the simpler path.

## Metadata

Scope: Custom PyTroch models, skip/fusion blocks, adapters, or depth
changes.

Owner: Model author / PR reviewer.

Cadence: Required on every architecture PR; lightweight run on exploratory
experiments.

## 1. Pre-Flight Lock (Before Training)

1. Freeze evaluation contracts: Pin dataset snapshot/version, train/val/test
   split IDs, preprocessing/feature schemas, and random seeds (minimum 2-3
   seeds for final sign-off; 1 seed allowed for rapid screening).
2. Define the metric bundle:

   - Overall: Primary task metric (e.g., PR-AUC/ROC-AUC, RMSE, F1, IoU)
   - Rare /fine-grained slices: Lowest-support cohorts, edge/minority
     classes, narrow bins, or boundary/localization metrics.
   - Stress / interference slices: Missingness-heavy rows, outlier/winsorized
     extremes, injected noise, and branch-muted evaluation ($scale = 0.0$ or
     gate forced off).
   - Systems: Steady-state $p50$ / $p95$ inference latency (batch size =
     production target and 1) and peak VRAM 
     ($torch.cuda.max_memory_allocated()$).
3. Declare "Keep" thresholds upfront: Example $delta_overall >= +0.002$ (or
   parity if simplifying), $delta_rare_slice >= -0.005$, $p95_latency
   <= 1.10x baseline$, $peak_VRAM <= 1.15x baseline$.

## 2. Required Ablation Matrix

Run all rows under identical optimizer, LR schedule, and epoch/step budgets:

| ID                 | Variant                                                          | Purpose                                 |
+--------------------+------------------------------------------------------------------+-----------------------------------------+
| AO (Baseline)      | Current prod or simplest plain residual ($x + F(x)$)             | Reference ceiling/floor                 |
| A1 (Target)        | Proposed skip / fusion / gating block                            | Primary hypothesis test                 |
| A2 (Mechanism off) | A1 with gate removed/forzen or dense concat swapped to plain add | Isolates which part helped              |
| A3 (Branch mute)   | A1 checkpoint evaluated with new branch zeroed ($scale = 0.0$)   | Detects branch interference & reliance  |
| A4 (Stress eval)   | A0 & A1 evaluated on noisy/missing/outlier slices                | Checks outlier sensitivity & robustness |

## 3. Execution Protocol

1. Train & checkpoint: Log $git_sha$, $config_hash$, $seed$, wall-clock train
   time, and gate health stats ($mean$, $std$, $% near 0$, $% near 1$ for any
   gated skip).
2. Measure systems in isolation: Warm up CUDA/CPU caches (e.g., 50-100 forward
   passes), then record $p50$ / $p95$ latency and reset/read peach VRAM with
   $torch.cuda.reset_peak_memory_stats()$ in $inference_mode()$.
3. Score slices from saved predictions: Never recompute slice definitions ad
   hoc after seeing errors; export per-row predictions + slice keys.
4. Check for failure signatures:

   - Over-smoothing: Depth up, overall flat, rare/fine-grained slice down.
   - Branch interference: $A3$ (muted) beats $A1$ (full) on any key slice.
   - Gate collapse: $frac_near_0$ or $frac_near_1$ exceeds ~0.8 early
     without accuracy gain.

## 4. Decision & Sign-Off Rules

- promote (A1): Passes overall, rare-slice, stress, and latency/VRAM gates
  (or beats A0 on systems while holding quality).
- Simplify (A0 or A2): A1 ties A0 on quality but adds VRAM, latency or gate
  complexity.
- Reject / Quarantine: Regresses rare/fine-grained slices beyond tolerance
  or shows unmitigated branch interference; attach the ablation table to the
  PR/issue before closing.

## 5. Minimal PR Reporting Template

```Markdown
### Ablation Summary ('<model_name>', seeds: `[42, 1337]`, batch: `B`, device: `<gpu:`)

| Variant          | Overall (mean) | Rare/Fine Slice | Stress Delta | p95 Latency (ms) | Peak VRAM (MB) | Gate Health (mean / %0 / %1) |
|------------------|---:|---:|---:|---:|---:|---|
| A0 Baseline      | | | | | | n/a      |
| A1 Target        | | | | | | n/a      |
| A2 Mechanism-off | | | | | | n/a      |
| A3 Muted (eval)  | | | | | | forced 0 |

**Decision:** Keep | Reject | Follow-up
**Notes:** Config hash, any slice regressions, and memory/fallback behavior.
```
