import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from OIRCFuse.models.blocks import Residual3DBlock, Residual2DBlock, UpsampleBlock2D
from OIRCFuse.models.contribution_controlled_dynamics import (
    ContributionWeightedRepresentationPropagator,
)
from OIRCFuse.models.trvm import build_trvm
from OIRCFuse.models.attenuation_head import AttenuationHead
from OIRCFuse.models.source_anchored_reconstruction import (
    SourceAnchoredBoundedReconstruction,
)
from OIRCFuse.losses.output_independent_evidence import cross_modal_disagreement


class Shared3DEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 48):
        super().__init__()
        C0 = base_channels
        C1 = C0 * 2
        C2 = C0 * 4
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, C0, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, C0),
            nn.GELU(),
            Residual3DBlock(C0),
            Residual3DBlock(C0),
        )
        self.down1 = nn.Sequential(
            nn.Conv3d(C0, C1, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.GroupNorm(8, C1),
            nn.GELU(),
            Residual3DBlock(C1),
            Residual3DBlock(C1),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(C1, C2, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.GroupNorm(8, C2),
            nn.GELU(),
            Residual3DBlock(C2),
            Residual3DBlock(C2),
            Residual3DBlock(C2),
            Residual3DBlock(C2),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p0 = self.stem(x)
        p1 = self.down1(p0)
        p2 = self.down2(p1)
        return (p0, p1, p2)


class RelativeContributionHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        mid = max(in_channels // 2, 16)
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(mid, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalInteraction(nn.Module):
    def __init__(self, C0: int, C1: int, C2: int):
        super().__init__()
        self.joint_proj0 = nn.Sequential(
            nn.Conv2d(C0 * 2, C0, kernel_size=1), nn.GELU()
        )
        self.joint_proj1 = nn.Sequential(
            nn.Conv2d(C1 * 2, C1, kernel_size=1), nn.GELU()
        )
        self.joint_proj2 = nn.Sequential(
            nn.Conv2d(C2 * 2, C2, kernel_size=1), nn.GELU()
        )
        self.gate_proj0 = nn.Conv2d(C0, C0, kernel_size=1)
        self.gate_proj1 = nn.Conv2d(C1, C1, kernel_size=1)
        self.gate_proj2 = nn.Conv2d(C2, C2, kernel_size=1)

    def forward(
        self, p0_all: torch.Tensor, p1_all: torch.Tensor, p2_all: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, C0, T, H, W = p0_all.shape
        _, M1, C1, _, H1, W1 = p1_all.shape
        _, M2, C2, _, H2, W2 = p2_all.shape
        p0_cat = torch.cat([p0_all[:, 0], p0_all[:, 1]], dim=1)
        p0_cat_flat = p0_cat.permute(0, 2, 1, 3, 4).reshape(B * T, C0 * 2, H, W)
        joint0 = self.joint_proj0(p0_cat_flat)
        gate0 = torch.sigmoid(self.gate_proj0(joint0))
        gate0 = gate0.reshape(B, T, C0, H, W).permute(0, 2, 1, 3, 4)
        p1_cat = torch.cat([p1_all[:, 0], p1_all[:, 1]], dim=1)
        p1_cat_flat = p1_cat.permute(0, 2, 1, 3, 4).reshape(B * T, C1 * 2, H1, W1)
        joint1 = self.joint_proj1(p1_cat_flat)
        gate1 = torch.sigmoid(self.gate_proj1(joint1))
        gate1 = gate1.reshape(B, T, C1, H1, W1).permute(0, 2, 1, 3, 4)
        p2_cat = torch.cat([p2_all[:, 0], p2_all[:, 1]], dim=1)
        p2_cat_flat = p2_cat.permute(0, 2, 1, 3, 4).reshape(B * T, C2 * 2, H2, W2)
        joint2 = self.joint_proj2(p2_cat_flat)
        gate2 = torch.sigmoid(self.gate_proj2(joint2))
        gate2 = gate2.reshape(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)
        p0_inter = p0_all * gate0.unsqueeze(1)
        p1_inter = p1_all * gate1.unsqueeze(1)
        p2_inter = p2_all * gate2.unsqueeze(1)
        return (p0_inter, p1_inter, p2_inter)


class BoundedResidualDecoder(nn.Module):
    def __init__(self, c0: int, c1: int, c2: int, residual_scale: float = 0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.up2 = UpsampleBlock2D(c2, c1, c1, num_blocks=2)
        self.up1 = UpsampleBlock2D(c1, c0, c0, num_blocks=2)
        self.out_conv = nn.Conv2d(c0, 1, kernel_size=3, padding=1)

    def forward(
        self, h_proj_t: torch.Tensor, s1_t: torch.Tensor, s0_t: torch.Tensor
    ) -> torch.Tensor:
        feat = self.up2(h_proj_t, s1_t)
        feat = self.up1(feat, s0_t)
        return self.out_conv(feat)


class OIRCFuseNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 48,
        num_sources: int = 2,
        temporal_block: str = "gru",
        residual_scale: float = 0.2,
        reliability_refiner: str = "gru",
        rel_normalize: str = "softmax",
        use_uncertainty: bool = True,
        use_source_faithful_decoder: bool = True,
        uncertainty_mode: str = "dirichlet",
        beta_min: float = 0.02,
        beta_max: float = 0.8,
        proj_eps: float = 0.05,
        use_range_projection: bool = True,
    ):
        super().__init__()
        self.num_sources = num_sources
        self.residual_scale = residual_scale
        assert rel_normalize in ("sigmoid", "softmax")
        self.rel_normalize = rel_normalize
        self.use_uncertainty = use_uncertainty
        self.use_source_faithful_decoder = use_source_faithful_decoder
        self.beta_min = beta_min
        self.beta_max = beta_max if beta_max is not None else residual_scale
        self.proj_eps = proj_eps
        self.use_range_projection = use_range_projection
        C0 = base_channels
        C1 = C0 * 2
        C2 = C0 * 4
        self._C0, self._C1, self._C2 = (C0, C1, C2)
        self.encoder = Shared3DEncoder(in_channels, base_channels)
        self.rel_head0 = RelativeContributionHead(C0)
        self.rel_head1 = RelativeContributionHead(C1)
        self.rel_head2 = RelativeContributionHead(C2)
        if temporal_block != "gru":
            raise ValueError("OIRC-Fuse uses GRU propagation")
        refiner_type = reliability_refiner
        self.refiner0 = build_trvm(refiner_type, C0, evidence_dim=8, hidden_dim=16)
        self.refiner1 = build_trvm(refiner_type, C1, evidence_dim=8, hidden_dim=16)
        self.refiner2 = build_trvm(refiner_type, C2, evidence_dim=8, hidden_dim=16)
        self.propagator = ContributionWeightedRepresentationPropagator(
            input_dim=C2, hidden_dim=C2, output_dim=C2, kernel_size=3
        )
        self.decoder = BoundedResidualDecoder(C0, C1, C2, residual_scale)
        self.cross_modal_interact = CrossModalInteraction(C0, C1, C2)
        if self.use_uncertainty:
            self.uncertainty_head = AttenuationHead(
                C0, mode=uncertainty_mode, num_sources=num_sources
            )
        else:
            self.uncertainty_head = None
        if self.use_source_faithful_decoder:
            self.source_faithful = SourceAnchoredBoundedReconstruction(
                beta_min=self.beta_min,
                beta_max=self.beta_max,
                use_uncertainty=self.use_uncertainty,
                use_range_projection=self.use_range_projection,
                eps=self.proj_eps,
            )
        else:
            self.source_faithful = None

    def forward(
        self,
        x: torch.Tensor,
        rel_biases: Optional[list[torch.Tensor]] = None,
        rel_grad_scale: float = 1.0,
    ) -> dict:
        B, M, T, C, H, W = x.shape
        p0_all, p1_all, p2_all = ([], [], [])
        for m in range(M):
            x_m = x[:, m].permute(0, 2, 1, 3, 4)
            p0, p1, p2 = self.encoder(x_m)
            p0_all.append(p0)
            p1_all.append(p1)
            p2_all.append(p2)
        p0_all = torch.stack(p0_all, dim=1)
        p1_all = torch.stack(p1_all, dim=1)
        p2_all = torch.stack(p2_all, dim=1)
        p0_inter, p1_inter, p2_inter = self.cross_modal_interact(p0_all, p1_all, p2_all)
        rel_out = self._compute_reliability(
            p0_inter, p1_inter, p2_inter, M, T, rel_biases
        )
        R0, R1, R2 = rel_out["R"]
        logits_raw = rel_out["logits_raw"]
        logits_refined = rel_out["logits_refined"]
        R_raw = rel_out["R_raw"]
        if rel_grad_scale < 1.0:
            R0_fuse = R0.detach() + rel_grad_scale * (R0 - R0.detach())
            R1_fuse = R1.detach() + rel_grad_scale * (R1 - R1.detach())
            R2_fuse = R2.detach() + rel_grad_scale * (R2 - R2.detach())
        else:
            R0_fuse, R1_fuse, R2_fuse = (R0, R1, R2)
        _, _, C2_dim, _, H2, W2 = p2_all.shape
        z = (R2_fuse * p2_all.permute(0, 1, 3, 2, 4, 5)).sum(dim=1)
        if self.propagator is not None:
            _, h_proj = self.propagator(z)
        else:
            h_proj = z
        _, _, C1_dim, _, H1, W1 = p1_all.shape
        _, _, C0_dim, _, H0, W0 = p0_all.shape
        s1 = (R1_fuse * p1_all.permute(0, 1, 3, 2, 4, 5)).sum(dim=1)
        s0 = (R0_fuse * p0_all.permute(0, 1, 3, 2, 4, 5)).sum(dim=1)
        h_proj_flat = h_proj.reshape(B * T, -1, H2, W2)
        s1_flat = s1.reshape(B * T, C1_dim, H1, W1)
        s0_flat = s0.reshape(B * T, C0_dim, H0, W0)
        delta_flat = self.decoder(h_proj_flat, s1_flat, s0_flat)
        delta = delta_flat.reshape(B, T, 1, H, W)
        x_gray = x.mean(dim=3, keepdim=True)
        base = (R0_fuse * x_gray).sum(dim=1)
        uncertainty = None
        if self.uncertainty_head is not None:
            joint_ctx0 = p0_inter.mean(dim=1)
            uncertainty = self.uncertainty_head(joint_ctx0, R0)
        disagreement = cross_modal_disagreement(x)
        if self.source_faithful is not None:
            fused = self.source_faithful(base, delta, source_gray=x_gray, U=uncertainty)
        else:
            fused = (base + self.residual_scale * torch.tanh(delta)).clamp(0, 1)
        out = {
            "fused": fused,
            "base": base,
            "delta": delta,
            "R": [R0, R1, R2],
            "R_raw": R_raw,
            "logits_raw": logits_raw,
            "logits_refined": logits_refined,
            "disagreement": disagreement,
        }
        if uncertainty is not None:
            out["uncertainty"] = uncertainty
        return out

    def _compute_reliability(
        self,
        p0_all: torch.Tensor,
        p1_all: torch.Tensor,
        p2_all: torch.Tensor,
        M: int,
        T: int,
        rel_biases: Optional[list[torch.Tensor]] = None,
    ) -> dict:
        B = p0_all.shape[0]
        logits0_list, logits1_list, logits2_list = ([], [], [])
        for m in range(M):
            logits0_list.append(self.rel_head0(p0_all[:, m]))
            logits1_list.append(self.rel_head1(p1_all[:, m]))
            logits2_list.append(self.rel_head2(p2_all[:, m]))
        A0_raw = torch.stack(logits0_list, dim=1).permute(0, 1, 3, 2, 4, 5)
        A1_raw = torch.stack(logits1_list, dim=1).permute(0, 1, 3, 2, 4, 5)
        A2_raw = torch.stack(logits2_list, dim=1).permute(0, 1, 3, 2, 4, 5)
        R0_raw = F.softmax(A0_raw, dim=1)
        R1_raw = F.softmax(A1_raw, dim=1)
        R2_raw = F.softmax(A2_raw, dim=1)
        if self.refiner0 is not None:
            A0_ref = self.refiner0(A0_raw, p0_all)
            A1_ref = self.refiner1(A1_raw, p1_all)
            A2_ref = self.refiner2(A2_raw, p2_all)
        else:
            A0_ref = A0_raw
            A1_ref = A1_raw
            A2_ref = A2_raw
        if rel_biases is not None:
            A0_ref = A0_ref + rel_biases[0]
            A1_ref = A1_ref + rel_biases[1]
            A2_ref = A2_ref + rel_biases[2]
        A0_centered = A0_ref - A0_ref.mean(dim=1, keepdim=True)
        A1_centered = A1_ref - A1_ref.mean(dim=1, keepdim=True)
        A2_centered = A2_ref - A2_ref.mean(dim=1, keepdim=True)
        if self.rel_normalize == "softmax":
            R0_out = F.softmax(A0_centered, dim=1)
            R1_out = F.softmax(A1_centered, dim=1)
            R2_out = F.softmax(A2_centered, dim=1)
        else:
            R0_sig = torch.sigmoid(A0_centered)
            R0_out = R0_sig / R0_sig.sum(dim=1, keepdim=True).clamp(min=1e-07)
            R1_sig = torch.sigmoid(A1_centered)
            R1_out = R1_sig / R1_sig.sum(dim=1, keepdim=True).clamp(min=1e-07)
            R2_sig = torch.sigmoid(A2_centered)
            R2_out = R2_sig / R2_sig.sum(dim=1, keepdim=True).clamp(min=1e-07)
        R0_softmax = F.softmax(A0_centered, dim=1)
        R1_softmax = F.softmax(A1_centered, dim=1)
        R2_softmax = F.softmax(A2_centered, dim=1)
        return {
            "R": [R0_out, R1_out, R2_out],
            "R_softmax": [R0_softmax, R1_softmax, R2_softmax],
            "R_raw": [R0_raw, R1_raw, R2_raw],
            "logits_raw": [A0_raw, A1_raw, A2_raw],
            "logits_refined": [A0_ref, A1_ref, A2_ref],
        }
