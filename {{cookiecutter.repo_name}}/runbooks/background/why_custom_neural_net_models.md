# Why build custom Neural Network models

You build a custom $nn.Module$ subclass in PyTorch when standard linear stacks
($nn.Sequential$) or off-the-shelf models cannot express your model's:

- data flow / branching,
- intermediate outputs, or
- custom computation.

## Custom Data Flow

You need a custom $nn.Module$ whenever your data cannot be expressed as a
single linear pipe ($nn.Sequential$), especially when you need:

- branching,
- residual/skip connections,
- mixture-of-experts / early exit,
- multi-modal fusion,
- dynamic/conditional routing, or
- stateful/custom tensor operations inside $forward()$.

### Custom Data Flow Scenario: Multi-Modal Fraud Detector with Gated Fusion

imagine you are building a real-time transaction fraud detector that consumes
three different representations of a transaction at once:

1. Tabular feature (amount, merchant category, velocity) -> dense encoder
2. Sequence history (last 20 transactions) -> GRU/Transformer encoder where
   I need the attention weights or last hidden state for auditing.
3. Device/graph embedding (precomputed node vector) -> projection layer

Here is why $nn.Sequential$ breaks down here:

- Inputs split into parallel branches with different shapes and tensor ranks.
- I need a learnable gating mechanism (e.g., weighting tabular vs. sequential
  evidence dynamically baed on transaction amount).
- I want $forward()$ to return both logits and an auxiliary tensor (like gate
  weights) during traning/debugging without mutating global state.

## Custom Residual / Dense Skips

Residual Skip ($x + F(x)$): element-wise addition and is best used with:

- ResNets
- ConvNeXt,
- Transformers ($x + attn(norm(x))$)
- U-Nets
- RL policies

Dense Skip ($torch.cat([x, F(x)], dim=1$)): Channel/feature concatenation:

- DenseNet-style encoders
- Compact medical/tabular nets
- feature-reuse ablations

Use residual (additive) skips whenever I need depth and scale with predictable
memory; use dense (concatenative) skips when I need aggresive feature reuse
on smaller/data-scarce regimes and can afford higher activation memory.

In PyTorch, both additative/concatenative approaches solve teh same core
optimization problem -- giving gradients and low-level signals directly
highways around non-linear layers -- but they differ sharply in how tensors
merge ($+$ vs. $torch.cat$), which changes memory traffic, parameter counts
and inductive bias.

## Mixture-of-Experts / early exit
## Multi-task heads
