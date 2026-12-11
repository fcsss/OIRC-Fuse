import torch
import torch.nn as nn
import torch.nn.functional as F
from OIRCFuse.models.convgru import ConvGRUCell


class EvidenceCompressor(nn.Module):
    def __init__(self, in_channels: int, evidence_dim: int = 8):
        super().__init__()
        self.compress = nn.Conv3d(in_channels, evidence_dim, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, M, C, T, H, W = feat.shape
        feat_flat = feat.reshape(B * M, C, T, H, W)
        evidence = self.compress(feat_flat)
        K = evidence.shape[1]
        return evidence.reshape(B, M, K, T, H, W)


class TemporalContributionVerifierGRU(nn.Module):
    def __init__(self, feat_channels: int, evidence_dim: int = 8, hidden_dim: int = 16):
        super().__init__()
        self.evidence_compressor = EvidenceCompressor(feat_channels, evidence_dim)
        input_dim = 1 + evidence_dim
        self.forward_gru = ConvGRUCell(input_dim, hidden_dim, kernel_size=3)
        self.backward_gru = ConvGRUCell(input_dim, hidden_dim, kernel_size=3)
        self.out_proj = nn.Conv2d(2 * hidden_dim, 1, kernel_size=1)

    def forward(self, logits: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        B, M, T, _, H, W = logits.shape
        evidence = self.evidence_compressor(feat)
        K = evidence.shape[2]
        logits_flat = logits.reshape(B * M, T, 1, H, W)
        evidence_flat = evidence.reshape(B * M, K, T, H, W).permute(0, 2, 1, 3, 4)
        refine_input = torch.cat([logits_flat, evidence_flat], dim=2)
        BM = B * M
        h_fwd = torch.zeros(
            BM,
            self.forward_gru.hidden_dim,
            H,
            W,
            device=logits.device,
            dtype=logits.dtype,
        )
        h_bwd = torch.zeros(
            BM,
            self.backward_gru.hidden_dim,
            H,
            W,
            device=logits.device,
            dtype=logits.dtype,
        )
        fwd_states = []
        for t in range(T):
            h_fwd = self.forward_gru(refine_input[:, t], h_fwd)
            fwd_states.append(h_fwd)
        bwd_states = [None] * T
        for t in range(T - 1, -1, -1):
            h_bwd = self.backward_gru(refine_input[:, t], h_bwd)
            bwd_states[t] = h_bwd
        delta_list = []
        for t in range(T):
            combined = torch.cat([fwd_states[t], bwd_states[t]], dim=1)
            delta_t = self.out_proj(combined)
            delta_list.append(delta_t)
        delta = torch.stack(delta_list, dim=1)
        refined = logits_flat + delta
        return refined.reshape(B, M, T, 1, H, W)


def build_trvm(
    refiner_type: str, feat_channels: int, evidence_dim: int = 8, hidden_dim: int = 16
) -> nn.Module:
    if refiner_type == "gru":
        return TemporalContributionVerifierGRU(feat_channels, evidence_dim, hidden_dim)
    raise ValueError(f"Unsupported contribution refiner: {refiner_type}")
