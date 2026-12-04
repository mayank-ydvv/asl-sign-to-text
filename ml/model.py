"""Conv1D + BiGRU classifier: (B, 32, in_dim) -> (B, n_classes) logits (spec section 7.4)."""
import torch
from torch import nn

import config


class SLRModel(nn.Module):
    def __init__(self, in_dim: int = config.FEAT_DIM, n_classes: int = config.N_CLASSES,
                 hidden: int = config.HIDDEN, kernel: int = config.KERNEL, verbose: bool = True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(config.DROPOUT_IN))
        self.conv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.GELU()
        self.gru = nn.GRU(hidden, hidden, config.GRU_LAYERS, batch_first=True, bidirectional=True,
                          dropout=config.DROPOUT_GRU)
        self.head = nn.Sequential(nn.Dropout(config.DROPOUT_HEAD), nn.Linear(4 * hidden, n_classes))
        if verbose:
            print(f"SLRModel: {sum(p.numel() for p in self.parameters()):,} parameters")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)  # (B, T, H)
        h = h + self.act(self.bn(self.conv(h.transpose(1, 2)))).transpose(1, 2)
        g, _ = self.gru(h)  # (B, T, 2H)
        return self.head(torch.cat([g.mean(dim=1), g.amax(dim=1)], dim=1))
