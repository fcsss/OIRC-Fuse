import torch
import torch.nn as nn


class SourceAnchoredBoundedReconstruction(nn.Module):
    def __init__(
        self,
        beta_min: float = 0.02,
        beta_max: float = 0.1,
        use_uncertainty: bool = False,
        use_range_projection: bool = False,
        eps: float = 0.05,
    ):
        super().__init__()
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.use_uncertainty = use_uncertainty
        self.use_range_projection = use_range_projection
        self.eps = eps

    def forward(
        self,
        base: torch.Tensor,
        delta: torch.Tensor,
        source_gray: torch.Tensor | None = None,
        U: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_uncertainty and U is not None:
            u = U.squeeze(1)
            beta = self.beta_min + (self.beta_max - self.beta_min) * torch.exp(-u)
        else:
            beta = self.beta_max
        y = base + beta * torch.tanh(delta)
        if self.use_range_projection and source_gray is not None:
            lo = source_gray.amin(dim=1) - self.eps
            hi = source_gray.amax(dim=1) + self.eps
            y = torch.max(torch.min(y, hi), lo)
        return y.clamp(0, 1)
