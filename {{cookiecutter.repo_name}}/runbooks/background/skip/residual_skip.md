# Residual Skips

Residual Skip ($x + F(x)$): element-wise addition and is best used with:

- ResNets
- ConvNeXt,
- Transformers ($x + attn(norm(x))$)
- U-Nets
- RL policies

## When to use Residual Skips

Pick residual connections as your default in custom PyTorch models when:

- Depth exceeds ~8-12 layers: Additive skips prevent degradation where
  deeper plain stacks train worse than shallower ones.
- Memory budget is tight or batch sizes are large: because activations
  don't accumulate along the channel axis, you can spend memory on
  higher resolution, larger batches OR wider hidden states.
- You are building a sequence, multimodal, or Transformer blocks: Pre-norm
  residual streams ($x + sublayer(norm(x))$) keep representing dimensions
  constant and simplify debugging.
- You have spatial/shape transitions: A $1x1$ conv (or linear projection)
  on the shortcut handles stride/channel changes cleanly.

## Example Code

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        self.shortcut = nn.Identity()
        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conf1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))
```

## Custom Residual / Dense Skips

Dense Skip ($torch.cat([x, F(x)], dim=1$)): Channel/feature concatenation:

- DenseNet-style encoders
- Compact medical/tabular nets
- feature-reuse ablations

Use residual (additive) skips whenever I need depth and scale with predictable
memory; use dense (concatenative) skips when I need aggresive feature reuse
on smaller/data-scarce regimes and can afford higher activation memory.

In PyTorch, both additative/concatenative approaches solve the same core
optimization problem -- giving gradients and low-level signals directly
highways around non-linear layers -- but they differ sharply in how tensors
merge ($+$ vs. $torch.cat$), which changes memory traffic, parameter counts
and inductive bias.
