import torch
import torch.nn as nn
import torch.nn.functional as F


class AttenuationHead(nn.Module):
    def __init__(self, in_channels: int, mode: str = "scalar", num_sources: int = 2):
        super().__init__()
        assert mode in ("scalar", "dirichlet")
        self.mode = mode
        self.num_sources = num_sources
        mid = max(in_channels // 2, 16)
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(mid, 1, kernel_size=3, padding=1),
        )

    def forward(
        self, context: torch.Tensor, R: torch.Tensor | None = None
    ) -> torch.Tensor:
        u_raw = self.net(context)
        if self.mode == "scalar":
            U = F.softplus(u_raw)
        else:
            c = self.num_sources + F.softplus(u_raw)
            U = self.num_sources / c
        return U.unsqueeze(3)
