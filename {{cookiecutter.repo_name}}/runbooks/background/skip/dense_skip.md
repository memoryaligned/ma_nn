# Dense Skips

Dense Skip ($torch.cat([x, F(x)], dim=1$)): Channel/feature concatenation:

- DenseNet-style encoders
- Compact medical/tabular nets
- feature-reuse ablations

## When to Choose Dense Skips

Pick dense (concatenative) skips in custom PyTorch models when:

- Early fine-grained features must stay unblended: unlike addition -- which
  forces a layer to overwrite or average old and new represenations in the
  same coordinates -- concatenation preserves raw earlier features for later
  layers to atttend to selectively.
- Data is limited and you want parameter efficiency per layer: Small growth
  rates (e.g., 16 - 32 new channels per layer) can outperform narrow plain
  stacks in low-data vision or signal tasks.
- You are doing multi-scale / multi-stage fusion: Think U-Net encoder-decoder
  skips, Highway/DenseNet blocks inside a single resolution stage, or
  concatenating embeddings from distinct modalities before a head.

## Example Code

```python
import torch
import torch.nn as nn


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.body(x)], dim=1)
```

## Custom Residual / Dense Skips

Use residual (additive) skips whenever I need depth and scale with predictable
memory; use dense (concatenative) skips when I need aggresive feature reuse
on smaller/data-scarce regimes and can afford higher activation memory.

In PyTorch, both additative/concatenative approaches solve the same core
optimization problem -- giving gradients and low-level signals directly
highways around non-linear layers -- but they differ sharply in how tensors
merge ($+$ vs. $torch.cat$), which changes memory traffic, parameter counts
and inductive bias.

## Practical PyTroch Pitfalls & Hybrid Patterns

1. Watch VRAM fragmentation with dense blocks: Concatenation allocates new
   contiguous tensors and inflates input widths to later convolutions. Always
   pair dense blocks with transition layers ($1x1$ conv to compress channels
   + pooling/striding) and consider $torch.utils.checkpoint$ if training is
   memory-bound.
2. Mind normalization placement: In residual blocks, $LayerNorm$ or $RMSNorm$
   on the branch ($x + f(norm(x))$) is usually easier to scale than post-norm.
   In dense blocks, $BatchNorm$ / $GroupNorm$ before each $Conv$ stabilizes
   varying channel scales.
3. Use hybrids in practice: Most modern custom architectures mix both --
   residual blocks inside each stage for scalable depth, and concatenation
   (or gated skips) across stages/branches (like U-Net decoder skips or
   feature-pyramid fusion) so spatial/semantic detail isn't averaged away.
4. Check initialization on wide residual stacks: If you stack dozens of
   residual blocks, zero-initializing the final norm/linear weight of each
   residual branch (or scaling residual branches) keeps early forward variance
   near 1.
