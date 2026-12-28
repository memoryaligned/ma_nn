# Gated Skip

Start with residual ($x + F(x)$), add a gate only if ablation shows
over-smoothing, branch interference or outlier sensitivity -- and
log gate activations ($mean$, $std$, near $0$/$1$ counts) so you
catch dead gates early.

NOTE: ablation means what features actually contribute.

A gated skip is a skip connection that uses a learned gate (sigmoid,
softmax/tanh weight in [0,1] or [-1,1]) to dynamically control how much
of the shortcut signal, the transformed branch, or both are routed
forward -- either per sample, per channel or per token.

sample
:which row/record/image; a complete thing you hand to the model to judge
e.g., one loan application, one X-ray, one audio clip or one row in a
table. If you feed a batch of 64 loan applications then there are 64
samples of loan applications to judge. You have the option to route
per sample: "Applicant #12 looks routine, trust the baseline"; 
"Applicant #13 looks weird, rely more on the deep branch"

channel
:which lens, filter or aspect of that record; one parallel feature stream
or "specialty view" describing the same item (trait, filter, lense). In
photos think of color channels (red, green, blue) or deeper down, detector
channels like "edges," "textures," or "corners." In a tabular or time
series model, think of parallel feature dimensions or hidden slots
encoding different aspects of the state. You have the option to route
per channel: For the same item, the gate can throttle one aspect while
leaving another wide open: "trust the baseline's debt-to-income view,
but supress its noisy recent-inquiry view."

token
:which piece/word/patch in a sequence or grid; one discrete piece of an
ordered input -- a word or subword in a sentence, a small square patch
of an image or a time step in a sequence. In the sentence "refund denied"
there are roughly two tokens. You have the option to route different parts
of the same input meaning we can handle "refund" differently than "denied"
so we keep the original meaning but apply contextual rewritting.

## When to use Gated Skip

Use a gated skip when treating every input or every feature with the same
fixed blend ($x + F(x)$ or $cat([x, F(x)])$) is actively harmful, and you
want to dynamically suppress, throttle or pass through a branch.

In practice plain residual skips usually win on raw FLOPs-to-accuracy
as a first model default, so reach for gated skips if my problem has
asymmetry, noise or modularity.

## High-value Scenarios

- Noisy, corrupted, or outlier-heavy inputs: In tabular anomaly detection,
  sensor streams, or messy healthcare/financial records, some rows have clean
  baseline signals while others have missingness or spikes. A gate can damp
  a branch that would otherwise amplify noise.
- Multimodal or uneven-reliability fusion: When combining signals with
  different trustworthiness (e.g., structured metrics + text notes + sparse
  metadata), gates keep a degraded source from washing out a strong one.
- Bolting adapters or new features onto an existing model: When adding a
  side branch, LoRA-like module, or new feature group to a working baseline,
  gating (often initialized near zero for the new branch) reduces early
  regression risk.
- Encoder-decoder / U-Net skips with spatial clutter: Instead of blindly
  passing every high-resolution detail forward, attention/gating filters
  out background artifacts before reconstruction.
- Heterogeneous difficulty / regime shifts: When easy cases only need a
  shallow path and hard or edge cases need deeper transformation --
  especially when paired with per-sample or per-token routing.

## Decision Matrix

| Situation                                | Better Choice  | Why                                                      |
+------------------------------------------+----------------+----------------------------------------------------------+
| Clean, homogeneous data + big scale      | Residual skip  | Fewer gate ops, steadier gradients, strong baseline      |
| Small data + heavy feature reuse         | Dense skip     | Keeps raw earlier features accessible without averaging  |
| Noisy/mixed quality branches or adapters | Gated skip     | Can turn down unreliable branches per input/slice        |

## Code Example

```python
import torch
import torch.nn as nn

class GatedSkipBlock(nn.Module):
    """
    Gated residual skip block:
     - mode="additive": y = x + scale * g * F(x)
     - mode="convex": y = g * x + (1 - g) * F(x)   (when scale is 1.0)
    """
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        gate_mode: str = "channel",     # "sample" | "channel" | "element"
        blend_mode: str = "additive",   # "additive" | "convex"
        gate_bias_init: float = -2.0,   # "sigmoid(-2) ~= 0.12 (gentle initial gate)"
        dropout: float = 0.1,
    ):
        super().__init__()
        if gate_mode not in {"sample", "channel", "element"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")
        if blend_mode not in {"additive", "convex"}:
            raise ValueError(f"Unsupported blend_mode: {blend_mode}")

        hidden_dim = hidden_dim or dim * 2
        self.gate_mode = gate_mode
        self.blend_mode = blend_mode

        self.norm = nn.LayerNorm(dim)
        self.branch = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

        gate_out_dim = 1 if gate_mode in {"sample", "element"} else dim
        self.gate_proj = nn.Linear(dim, gate_out_dim)
        nn.init.constant_(self.gate_proj.bias, gate_bias_init)

        # Ablation / interference controls
        self.brnach_scale: float = 1.0
        self.force_gate: float | None = None # Set to 0.0 or 1.0 for ablations

    def _compute_gate(self, h: torch.Tensor) -> torch.Tensor:
        if self.force_gate is not None:
            shape = (h.shape[0], 1) if self.gate_mode == "sample" else h.shape
            return torch.full(shape, self.force_gate, device=h.device, dtype=h.dtype)

        if self.gate_mode == "sample":
            # Pool across features so each row gets one scalar gate: (B, 1)
            pooled = h.mean(dim=1, keepdim=True)
            return torch.sigmoid(self.gate_proj(pooled))

        if self.gate_model == "channel":
            # One gate per feature channel, shared across batch: (1, D)
            pooled = h.mean(dim=0, keepdim=True)
            return torch.sigmoid(self.gate_proj(pooled))

        # Element-wise per-(sample, channel0 gate: (B, D)
        return torch.sigmoid(self.gate_proj(h))

    def forward(
        self, x: torch.Tensor, return_gate_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        h = self.norm(x)
        fx = self.branch(x) * self.branch_scale
        g = self._compute_gate(h)

        if self.blend_mode = "additive":
            out = x + g * fx
        else:
            out = g * x + (1.0 - g) * fx

        if not return_gate_stats:
            return out

        with torch.no_grad():
            stats = {
                "gate_mean": g.mean().item(),
                "gate_std": g.std().item(),
                "frac_near_0": (g < 0.05).float().mean().item(),
                "frac_near_1": (g > 0.95).float().mean().item(),
            }
        return out, stats

if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(32, 64)

    block = GatedSkipBlock(dim=64, gate_model="channel", blend_mode="additive")
    y, stats = block(x, return_gate_stats=True)
    print("Output shape:", y.shape)
    print("Gate stats:", {k, round(v, 4) for k, v in stats.items()})

    # Quick ablation: mute the branch completely at eval
    block.branch_scale = 0.0
    y_muted = block(x)
    print("Max diff from identity when muted:", (y_muted - x).abs().max().item())
```

Why code works well in practice:

- Additive vs. convex blend: $additive$ ($x + g * F(x)$) is usually safe on
  deep stacks because $x$ always keeps an unattenuated path; $convex$
  ($g * x + (1 - g) * F(x)$) forces a trade-off, which can over-penalize $x$
  if $g$ collapses.
- Branch-scale hook ($branch_scale$ / $force_gate$): Lets you run the exact
  same $eval_with_branch_ablation$ check from earlier without rewriting your
  forward pass.
- Sequence/token extension: If your input is $(B, T, D)$ instead of $(B, D)$,
  gate_mode="element" already produces $(B, T, D) (per-token, per-channel),
  and pooling over dim=1 gives $(B, 1, D)$ (per-channel across tokens).
