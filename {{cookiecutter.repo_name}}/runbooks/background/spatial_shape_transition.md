# Spatial/Shape Transition

Building shape adapters rather than feature-extracting bodies so
$shortcut(x) + F(x)$ can execute.

A spatial/shape transition is a point in a neural network where the tensors
dimensions change from one stage to the next -- either its spatial size
(height/width in images, sequence length in time series) or its feature
width (channel count or embedding dimension).

A shortcut (projection/downsample path on the skip branch) is used to handle
those changes wheneve ryou still want a residual addition ($shortcut(x) + F(x))
becaues PyTorch's $+$ requires identical tensor shapes.

## When to Use a Shortcut for Stride/Channel Changes

Use a projection shortcut on the skip path when:

- You are inside a residual stage and changing resolution or width (e.g.,
  ResNet stage 2 -> 3: $stride=2$, $64 -> 128$ channels).
- You want to preserve the additive gradient highway across stages instead
  of breaking it with a plain non-residual layer.
- You are doing multi-scale alignment before addition (matching coarse/fine
  grids to the same target shape).

When NOT to force a projection shortcut:

- Shape is already constant: Use $nn.Identity()$ -- no extra weights needed.
- You want zero-parameter downsampling: A pooling/strided-avg shortcut works
  in some designs, though it can't change channel counts on its own.
- You're concatenating instead of adding ($torch.cat$): Channel mismatches
  don't block concatenation (only spatial/sequence dims must match), though
  you may still downsample spatial dims to align them.

## Code Example

```python
import torch
import torch.nn as nn


class TransitionResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conf1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLu(inplace=True)
        self.conf2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Clean shortcut: only materialize a projection when the shape acdtually changes
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fx = self.act(self.bn1(self.conv1(x)))
        fx = self.bn2(self.conv2(fx))
        return self.act(self.shortcut(x) + fx)
```

NOTE: notice the $BatchNorm2d$ inside $self.shortcut$: pairing the $1x1$
projection with normalization is a classic part of doing the transition
"cleanly" so the skip branch doesn't drift out of scale relative to $fx$.

NOTE: a neural network skip connection is usually a $1x1$ convolution
($nn.Conv2d(..., kernel_size=1)$) for feature maps or a $nn.Linear$
layer (aka project is a learned linear map)

## Stride Change (spatial / resolution change)

A $stride=1$ moves one pixel/step at a time so height and width stay roughly
the same so a $64x64$ transitions to a $64x64$. A $stride=2$ skips every other
position, cutting height and weidth roughly in half so a $64x64$ -> $32x32$.

This is a transition because if the main branch $F(x)$ uses $stride=2$, it's
output is smaller than the raw skip $x$. Adding them directly raises a
shape-mismatch error.

## Channel Change (width / representation-capcity change)

Channels (or $dim$ in a linear/Transformer layer) are the number of parallel
feature streams per position.

- Going from $64$ channels to $128$ channels is a channel change (widening
  the representation so the network can hold more concepts at coarser
  resolution).
- Why it's a transition: if $F(x)$ outputs 128 channels and $x$ only has 64,
  you can't add them element-wise without either expanding $x$ or projecting
  $F(x) down.

## What a "clean" transition is

1. Shape & dtype contract: The shortcut outputs the exact $(batch,
   out_channels, H_out, W_out)$ or $(B, T_out, D_out)$ shape and dtype needed
   by $+$, with no ad-hoc reshaping/padding hacks scattered in $forward()$.
2. Spatial alignment: Downsampling on the skip matches the stride/padding/
   alignment of $F(x)$ so pixels/tokens correspond to the same region rather
   than shifting by half a cell.
3. Scale/variance stability: A projection (typically $1x1$ conv + norm, or
   $Linear$ + norm) keeps magnitudes comparable to $F(x) instead of letting
   unscaled identity values drown out the branch.
4. Predictable systems cost: Minimal extra parameters, no hidden tensor
   copies from awkward slicing, and easy $torch.compile$/ONNX/export 
   behavior.
