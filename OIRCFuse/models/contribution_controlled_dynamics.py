import torch
import torch.nn as nn
import math
from OIRCFuse.models.convgru import BidirectionalConvGRU


class ContributionWeightedRepresentationPropagator(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, kernel_size: int = 3
    ):
        super().__init__()
        self.bigru = BidirectionalConvGRU(input_dim, hidden_dim, kernel_size)
        self.proj = nn.Conv2d(2 * hidden_dim, output_dim, kernel_size=1)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = z.shape
        h_raw = self.bigru(z)
        h_flat = h_raw.reshape(B * T, -1, H, W)
        h_proj = self.proj(h_flat).reshape(B, T, -1, H, W)
        return (h_raw, h_proj)
