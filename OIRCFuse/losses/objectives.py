import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from OIRCFuse.utils.image_utils import sobel_filter
from OIRCFuse.losses import output_independent_evidence as RL


class OIRCFuseObjective(nn.Module):
    def __init__(
        self,
        w_rec: float = 1.0,
        w_rel: float = 0.5,
        w_temp: float = 0.2,
        w_rel_temp: float = 0.1,
        w_rel_smooth: float = 0.05,
        w_scale: float = 0.05,
        w_res: float = 0.01,
        w_entropy: float = 0.02,
        num_sources: int = 2,
        smooth_alpha: float = 10.0,
        curriculum_cfg: dict = None,
        use_uncertainty: bool = False,
    ):
        super().__init__()
        self.w_rec = w_rec
        self.w_rel = w_rel
        self.w_temp = w_temp
        self.w_rel_temp = w_rel_temp
        self.w_rel_smooth = w_rel_smooth
        self.w_scale = w_scale
        self.w_res = w_res
        self.w_entropy = w_entropy
        self.num_sources = num_sources
        self.smooth_alpha = smooth_alpha
        self.use_uncertainty = use_uncertainty
        self._curriculum_cfg = curriculum_cfg
        self._target_w_rel = w_rel
        self._target_w_rel_temp = w_rel_temp
        self._target_w_rel_smooth = w_rel_smooth
        self._target_w_entropy = w_entropy

    def update_weights(self, current_iter: int) -> None:
        if self._curriculum_cfg is None:
            return
        cfg = self._curriculum_cfg
        min_frac = cfg.get("min_weight_fraction", 0.0)
        ramp_type = cfg.get("ramp_type", "cosine")
        rel_start = cfg["rel_start_iter"]
        rel_full = cfg["rel_full_iter"]
        self.w_rel = self._ramp(
            current_iter, rel_start, rel_full, self._target_w_rel, min_frac, ramp_type
        )
        self.w_rel_temp = self._ramp(
            current_iter,
            cfg.get("rel_temp_start_iter", rel_start),
            cfg.get("rel_temp_full_iter", rel_full),
            self._target_w_rel_temp,
            min_frac,
            ramp_type,
        )
        self.w_rel_smooth = self._ramp(
            current_iter,
            cfg.get("rel_smooth_start_iter", rel_start),
            cfg.get("rel_smooth_full_iter", rel_full),
            self._target_w_rel_smooth,
            min_frac,
            ramp_type,
        )
        self.w_entropy = self._ramp(
            current_iter,
            cfg.get("entropy_start_iter", rel_start),
            cfg.get("entropy_full_iter", rel_full),
            self._target_w_entropy,
            min_frac,
            ramp_type,
        )

    @staticmethod
    def _ramp(
        current_iter: int,
        start: int,
        end: int,
        target: float,
        min_frac: float,
        ramp_type: str,
    ) -> float:
        if current_iter < start:
            return target * min_frac
        if current_iter >= end:
            return target
        progress = (current_iter - start) / (end - start)
        if ramp_type == "cosine":
            progress = 0.5 * (1 - math.cos(math.pi * progress))
        return target * (min_frac + (1.0 - min_frac) * progress)

    def forward(
        self, outputs: dict, clean: torch.Tensor, sources: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        fused = outputs["fused"]
        base = outputs["base"]
        delta = outputs["delta"]
        R_list = outputs["R"]
        U = outputs.get("uncertainty", None)
        vis = sources[:, 0]
        ir = sources[:, 1]
        B, T, C, H, W = fused.shape
        fused_flat = fused.reshape(B * T, C, H, W)
        vis_flat = vis.reshape(B * T, vis.shape[2], H, W)
        ir_flat = ir.reshape(B * T, ir.shape[2], H, W)

        def to_y(x):
            if x.shape[1] == 3:
                return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            return x

        y_f = to_y(fused_flat)
        y_v = to_y(vis_flat)
        y_i = to_y(ir_flat)
        diff = y_i - y_v
        weight = torch.sigmoid(5 * diff)
        y_soft = weight * y_i + (1 - weight) * y_v
        loss_max = F.l1_loss(y_soft, y_f)
        loss_consist = F.l1_loss(y_v, y_f) + F.l1_loss(y_i, y_f)
        grad_f = sobel_filter(y_f)
        grad_v = sobel_filter(y_v)
        grad_i = sobel_filter(y_i)
        grad_diff = grad_i - grad_v
        grad_weight = torch.sigmoid(5 * grad_diff)
        grad_soft = grad_weight * grad_i + (1 - grad_weight) * grad_v
        loss_grad = F.l1_loss(grad_soft, grad_f)
        edge_w = torch.exp(-10 * (grad_v - grad_i).abs())
        loss_grad_edge = (edge_w * (grad_f - grad_soft).abs()).mean()
        loss_rec = loss_max + loss_consist + loss_grad + 0.5 * loss_grad_edge
        loss_temp = self._temporal_loss(fused, vis)
        loss_res = self._residual_loss(delta)
        e_pred = RL.motion_compensated_predictability(sources)
        D = RL.cross_modal_disagreement(sources)
        G = RL.disagreement_gate(D)
        Q, M_conf = RL.external_reliability_target(sources, e_pred=e_pred)
        loss_verification = RL.external_evidence_loss(
            R_list, Q, M_conf, U=U if self.use_uncertainty else None
        )
        loss_propagation = RL.disagreement_gated_selectivity(
            R_list, G
        ) + RL.motion_compensated_temporal(R_list[0])
        loss_smooth_rel = self._reliability_spatial_smooth(R_list)
        loss_scale = self._cross_scale_loss(R_list)
        loss_entropy = RL.entropy_band_loss(R_list, D, self.num_sources)
        total = (
            self.w_rec * loss_rec
            + self.w_temp * loss_temp
            + self.w_res * loss_res
            + self.w_rel * loss_verification
            + self.w_rel_temp * loss_propagation
            + self.w_rel_smooth * loss_smooth_rel
            + self.w_scale * loss_scale
            + self.w_entropy * loss_entropy
        )
        return {
            "total": total,
            "rec": loss_rec,
            "temp": loss_temp,
            "res": loss_res,
            "rel": loss_verification,
            "rel_temp": loss_propagation,
            "rel_smooth": loss_smooth_rel,
            "scale": loss_scale,
            "entropy": loss_entropy,
        }

    def _temporal_loss(self, fused: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        if fused.shape[1] < 2:
            return torch.tensor(0.0, device=fused.device)

        def _luma(x):
            if x.shape[2] == 3:
                return (
                    0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
                )
            return x

        f = _luma(fused)
        c = _luma(clean)
        diff_fused = f[:, 1:] - f[:, :-1]
        diff_clean = c[:, 1:] - c[:, :-1]
        return F.l1_loss(diff_fused, diff_clean)

    def _reliability_spatial_smooth(self, R_list: list) -> torch.Tensor:
        total = torch.tensor(0.0, device=R_list[0].device)
        for R_s in R_list:
            R_diff_x = (R_s[:, :, :, :, :, 1:] - R_s[:, :, :, :, :, :-1]).abs()
            R_diff_y = (R_s[:, :, :, :, 1:, :] - R_s[:, :, :, :, :-1, :]).abs()
            total = total + R_diff_x.mean() + R_diff_y.mean()
        return total / len(R_list)

    def _cross_scale_loss(self, R_list: list) -> torch.Tensor:
        total = torch.tensor(0.0, device=R_list[0].device)
        for i in range(len(R_list) - 1):
            R_fine = R_list[i]
            R_coarse = R_list[i + 1]
            B, M, T, _, Hf, Wf = R_fine.shape
            R_coarse_flat = R_coarse.reshape(
                B * M * T, 1, R_coarse.shape[-2], R_coarse.shape[-1]
            )
            R_coarse_up = F.interpolate(
                R_coarse_flat, size=(Hf, Wf), mode="bilinear", align_corners=False
            )
            R_coarse_up = R_coarse_up.reshape(B, M, T, 1, Hf, Wf)
            total = total + F.l1_loss(R_coarse_up, R_fine)
        return total / max(len(R_list) - 1, 1)

    def _residual_loss(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.abs().mean()
