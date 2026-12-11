import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "warp",
    "charbonnier",
    "motion_compensated_predictability",
    "cross_modal_disagreement",
    "disagreement_gate",
    "source_quality",
    "external_reliability_target",
    "external_evidence_loss",
    "entropy_band_loss",
    "disagreement_gated_selectivity",
    "motion_compensated_temporal",
]


def charbonnier(x: torch.Tensor, eps: float = 0.001) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps)


def warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    N, C, H, W = img.shape
    device, dtype = (img.device, img.dtype)
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    base = torch.stack((xs, ys), dim=0).unsqueeze(0)
    coords = base + flow
    coords_x = 2.0 * coords[:, 0] / max(W - 1, 1) - 1.0
    coords_y = 2.0 * coords[:, 1] / max(H - 1, 1) - 1.0
    grid = torch.stack((coords_x, coords_y), dim=-1)
    return F.grid_sample(
        img, grid, mode="bilinear", padding_mode="border", align_corners=True
    )


def _occlusion_confidence(fwd_err: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
    return torch.exp(-scale * fwd_err)


def motion_compensated_predictability(
    sources: torch.Tensor,
    flows_fwd: torch.Tensor | None = None,
    flows_bwd: torch.Tensor | None = None,
    use_occlusion: bool = True,
) -> torch.Tensor:
    B, M, T, C, H, W = sources.shape
    gray = sources.mean(dim=3, keepdim=True)
    e_pred = torch.zeros(B, M, T, 1, H, W, device=sources.device, dtype=sources.dtype)
    for m in range(M):
        for t in range(T):
            terms = []
            confs = []
            cur = gray[:, m, t]
            if t - 1 >= 0:
                prev = gray[:, m, t - 1]
                if flows_fwd is not None:
                    prev = warp(prev, flows_fwd[:, m, t])
                err = charbonnier(cur - prev)
                c = (
                    _occlusion_confidence(err)
                    if use_occlusion
                    else torch.ones_like(err)
                )
                terms.append(c * err)
                confs.append(c)
            if t + 1 < T:
                nxt = gray[:, m, t + 1]
                if flows_bwd is not None:
                    nxt = warp(nxt, flows_bwd[:, m, t])
                err = charbonnier(cur - nxt)
                c = (
                    _occlusion_confidence(err)
                    if use_occlusion
                    else torch.ones_like(err)
                )
                terms.append(c * err)
                confs.append(c)
            if terms:
                num = torch.stack(terms, 0).sum(0)
                den = torch.stack(confs, 0).sum(0).clamp(min=1e-06)
                e_pred[:, m, t] = num / den
    return e_pred


def _grad_mag(gray_bt1hw: torch.Tensor) -> torch.Tensor:
    from OIRCFuse.utils.image_utils import sobel_filter

    B, T, _, H, W = gray_bt1hw.shape
    g = sobel_filter(gray_bt1hw.reshape(B * T, 1, H, W))
    return g.reshape(B, T, 1, H, W)


def cross_modal_disagreement(
    sources: torch.Tensor, eta_intensity: float = 1.0, eta_grad: float = 1.0
) -> torch.Tensor:
    gray = sources.mean(dim=3)
    a = gray[:, 0].unsqueeze(2)
    b = gray[:, 1].unsqueeze(2)
    d_int = (a - b).abs()
    d_grad = (_grad_mag(a) - _grad_mag(b)).abs()
    D = eta_intensity * d_int + eta_grad * d_grad
    maxv = D.amax(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-06)
    return (D / maxv).clamp(0, 1)


def disagreement_gate(
    D: torch.Tensor, kappa: float = 10.0, delta: float = 0.2
) -> torch.Tensor:
    return torch.sigmoid(kappa * (D - delta))


def source_quality(sources: torch.Tensor) -> torch.Tensor:
    B, M, T, C, H, W = sources.shape
    gray = sources.mean(dim=3, keepdim=True)
    q = torch.zeros(B, M, T, 1, H, W, device=sources.device, dtype=sources.dtype)
    for m in range(M):
        q[:, m] = _grad_mag(gray[:, m])
    maxv = q.amax(dim=(1, 2, 3, 4, 5), keepdim=True).clamp(min=1e-06)
    return q / maxv


def external_reliability_target(
    sources: torch.Tensor,
    e_pred: torch.Tensor | None = None,
    alpha_pred: float = 1.0,
    alpha_quality: float = 0.5,
    tau: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, M, T, C, H, W = sources.shape
    S = torch.zeros(B, M, T, 1, H, W, device=sources.device, dtype=sources.dtype)
    if e_pred is not None:
        S = S - alpha_pred * e_pred
    S = S + alpha_quality * source_quality(sources)
    Q = F.softmax(S / tau, dim=1)
    if M >= 2:
        top2 = torch.topk(S, k=2, dim=1).values
        margin = (top2[:, 0] - top2[:, 1]).unsqueeze(1)
    else:
        margin = torch.ones(B, 1, T, 1, H, W, device=S.device, dtype=S.dtype)
    M_conf = torch.sigmoid(5.0 * margin)
    return (Q, M_conf)


def external_evidence_loss(
    R_list: list[torch.Tensor],
    Q: torch.Tensor,
    M_conf: torch.Tensor,
    U: torch.Tensor | None = None,
) -> torch.Tensor:
    eps = 1e-07
    Q = Q.detach()
    total = R_list[0].new_zeros(())
    for R_s in R_list:
        _, _, _, _, Hs, Ws = R_s.shape
        Qd = _resize_rel(Q, Hs, Ws)
        Mc = _resize_scalar(M_conf, Hs, Ws)
        w = Mc
        if U is not None:
            w = w * torch.exp(-_resize_scalar(U, Hs, Ws))
        kl = (Qd * (torch.log(Qd.clamp(eps)) - torch.log(R_s.clamp(eps)))).sum(
            dim=1, keepdim=True
        )
        total = total + (w * kl).mean()
    return total / len(R_list)


def entropy_band_loss(
    R_list: list[torch.Tensor],
    D: torch.Tensor,
    num_sources: int,
    h_lo_frac: float = 0.2,
    h_hi_frac: float = 0.95,
) -> torch.Tensor:
    eps = 1e-07
    Hmax_abs = float(torch.log(torch.tensor(float(num_sources))))
    total = R_list[0].new_zeros(())
    for R_s in R_list:
        _, _, _, _, Hs, Ws = R_s.shape
        Dd = _resize_scalar(D.unsqueeze(1), Hs, Ws).squeeze(1)
        H = -(R_s.clamp(eps) * torch.log(R_s.clamp(eps))).sum(dim=1)
        H_max = Hmax_abs * (h_hi_frac - (h_hi_frac - h_lo_frac) * Dd)
        H_min = Hmax_abs * h_lo_frac * (1.0 - Dd)
        band = torch.relu(H_min - H) + torch.relu(H - H_max)
        total = total + band.mean()
    return total / len(R_list)


def disagreement_gated_selectivity(
    R_list: list[torch.Tensor], G: torch.Tensor
) -> torch.Tensor:
    total = R_list[0].new_zeros(())
    for R_s in R_list:
        _, _, _, _, Hs, Ws = R_s.shape
        Gd = _resize_scalar(G.unsqueeze(1), Hs, Ws).squeeze(1)
        r0 = R_s[:, 0]
        var_local = _local_variance(r0)
        total = total - (Gd * var_local).mean()
    return total / len(R_list)


def motion_compensated_temporal(
    seq: torch.Tensor,
    flows: torch.Tensor | None = None,
    conf: torch.Tensor | None = None,
) -> torch.Tensor:
    if seq.dim() == 6:
        B, M, T, C, H, W = seq.shape
        if T < 2:
            return seq.new_zeros(())
        cur = seq[:, :, 1:].reshape(-1, C, H, W)
        prev = seq[:, :, :-1].reshape(-1, C, H, W)
        if flows is not None:
            prev = warp(prev, flows[:, :, 1:].reshape(-1, 2, H, W))
        diff = (cur - prev).abs()
    else:
        B, T, C, H, W = seq.shape
        if T < 2:
            return seq.new_zeros(())
        cur = seq[:, 1:].reshape(-1, C, H, W)
        prev = seq[:, :-1].reshape(-1, C, H, W)
        if flows is not None:
            prev = warp(prev, flows[:, 1:].reshape(-1, 2, H, W))
        diff = (cur - prev).abs()
    if conf is not None:
        diff = conf * diff
    return diff.mean()


def _resize_rel(R: torch.Tensor, Hs: int, Ws: int) -> torch.Tensor:
    eps = 1e-07
    B, M, T, _, H, W = R.shape
    if H == Hs and W == Ws:
        out = R
    else:
        out = F.interpolate(
            R.reshape(B * M * T, 1, H, W),
            size=(Hs, Ws),
            mode="bilinear",
            align_corners=False,
        ).reshape(B, M, T, 1, Hs, Ws)
    return (out / out.sum(dim=1, keepdim=True).clamp(min=eps)).clamp(eps)


def _resize_scalar(x: torch.Tensor, Hs: int, Ws: int) -> torch.Tensor:
    B, A, T, _, H, W = x.shape
    if H == Hs and W == Ws:
        return x
    return F.interpolate(
        x.reshape(B * A * T, 1, H, W),
        size=(Hs, Ws),
        mode="bilinear",
        align_corners=False,
    ).reshape(B, A, T, 1, Hs, Ws)


def _local_variance(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    B, T, C, H, W = x.shape
    xf = x.reshape(B * T, C, H, W)
    pad = k // 2
    mean = F.avg_pool2d(F.pad(xf, [pad] * 4, mode="reflect"), k, stride=1)
    mean2 = F.avg_pool2d(F.pad(xf * xf, [pad] * 4, mode="reflect"), k, stride=1)
    var = (mean2 - mean * mean).clamp(min=0.0)
    return var.reshape(B, T, C, H, W)
