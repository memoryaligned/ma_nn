# Multi-Scale / Multi-Stage fusion

Is the practice of combining representations from different resolutions,
time horizons, or network depths inside a model so downstream layers can
use both fine-grained local details and broad global context at the same
time.

In plain terms, earlier stages see:

- edges,
- exact ticks, or
- raw tokens

while later stages see:

- objects,
- regimes,
- overall meaning.

Treat fusion as a targeted architectural hypothesis, not automatic decoration:
align shapes/scales cleanly (interpolation, strided convs, or pooling), watch
out for scale mismatch (norms differing by 10x across stages before merging --
normalize or project first), and validate with the same ablation checks you
would use for skips (overall metric, rare/fine-grained slice and latency/
VRAM).

## Quick distinction between Multi-Scale vs. Multi-Stage

- Multi-scale fusion combines representations at different granularities
  (e.g., 64x64 vs. 16x16) feature maps, 5-minute vs. 90-day lookbacks,
  character vs paragraph context).
- Multi-stage fusion combines representations across processing depths or
  modalities (e.g., U-Net encoder-to-decoder skips, early/mid/late
  Transformer layers, or structured features fused with unstructured
  text).

They overlap heavily -- a U-Net skip connection is both multi-scale
(different spatial resolutions) and multi-stage (encoder stage into
decoder stage).

## What Problem it Solves

1. The "zoomed-in vs. zoomed-out" trade-off: Narrow/deep layers caputre but
   blur precision (bad for small defects, exact boundaries, or sharp spikes).
   Shallow/wide layers stay sharp but lack global context (bad for
   ambiguity or regime shifts).
2. Information bottlenecking / lossy downsampling: Pooling, striding, or
   compressing into a single bottleneck vector discards rare or
   high-frequency signals that later layers can't reconstruct on their own.
3. Uneven signal reliability across horizons: Some tasks need immediate local
   cues (e.g., a sudden spike in a signal), while others need slow trends
   (e.g., baseline drift). Fusing stages lets the model condition one on the
   other.
4. Cross-granularity alignment: In multimodal or tabular + sequence systems,
   different encoders naturally peak at different abstraction levels;
   fusing mid-level representations avoids vorcing everyting through a
   single late bottleneck.

## When to Use It (and when to skip it)

Use it:

- Localization or precision matters alongside context: Segmentation, anomaly
  localization, change-point detection, or exact-value forecasting.
- Small or rare signals coexist with big patterns: Tiny lesions in scans,
  sparse fraud/claims spikes, or subtle wording changes in long documents.
- Inputs span multiple time frames or modalities: Multi-window time series,
  sensor + log streams, or tabular covariates + embeddings.
- Single-stage late fusion underfits: Concatenating only final embedding loses
  intermediate cues that were already separable earlier.

Skip it:

- The task is purely global and already well-served by a clean backbone: Simple
  classification or well-behaved embeddings often don't need extra 
  pyramid/skip branches.
- Memory/latency budgets are tight: Keeping multiple intermediate tensors alive
  increases VRAM, bandwidth, and deployment complexity -- especially in streaming
  real-time inferences.
- Data is tiny and branches overfit: Extra fusion heads add parameters that can
  memorized spurious correlations if you don't regularize them or ablate.

## Common Fusion Mechanisms in PyTorch

| Pattern                           | How it Combines Views                                    | Trade-off                                            |
+-----------------------------------+----------------------------------------------------------+------------------------------------------------------+
| Concatenation + projection        | Resize/align, $torch.cat$, then $1x1$ conv or Linear     | Preserves distinct signals; high width/VRAM          |
| Additive / pyramid (FPN-style)    | Upsample/project coarse features and add to fine         | Fast and compact; can blur competing details         |
| Gated / attention fusion          | Learned weights/gates balance scales or stages per input | Handles noisy/unreliable scales; extra gate overhead |
| Late/intermediate feature pooling | Concatenate pooled stats from selected layers            | Simple to retrofit; less spatial/token alignment     |
