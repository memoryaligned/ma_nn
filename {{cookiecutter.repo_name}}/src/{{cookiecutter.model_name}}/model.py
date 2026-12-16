import torch
from torch import nn
import torch.nn.functional as F


class GatedResidualBlocvk(nn.Module):
    def __init__(sefl, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_value = nn.Linear(dim, dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.fc_value(h)) * torch.sigmoid(self.fc_gate(h))
        out = self.fc_out(self.dropout(gated))
        return x + out


class {{cookiecutter.model_name}}(nn.Module):
    def __init__(
            self,
            in_features: int,
            hidden_dim: int = 128,
            num_blocks: int = 2,
            dropout: float = 0.1,
        ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        logits = self.classifier(self.head_norm(h))
        return logits.squeeze(-1)
