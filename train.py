import argparse
import os
import time
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from OIRCFuse.utils.config import load_config
from OIRCFuse.utils.logger import get_logger
from OIRCFuse.utils.misc import set_seed, EMAModel, count_parameters
from OIRCFuse.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    extract_model_state,
)
from OIRCFuse.losses import OIRCFuseObjective
from OIRCFuse.data import PairedVideoDataset
from OIRCFuse.factory import build_model
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Train OIRC-Fuse")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--local_rank", type=int, default=-1, help="DDP local rank")
    return parser.parse_args()


def build_dataset(cfg: dict, split: str = "train"):
    ds_cfg = cfg["datasets"][split]
    ds_type = ds_cfg.get("type", "PairedVideoDataset")
    if ds_type != "PairedVideoDataset":
        raise ValueError(f"Unsupported dataset type: {ds_type!r}")
    return PairedVideoDataset(
        vis_root=ds_cfg["visible_root"],
        ir_root=ds_cfg["infrared_root"],
        clip_len=ds_cfg.get("clip_len", 5),
        patch_size=ds_cfg.get("patch_size", 128),
        augment=ds_cfg.get("augment", True),
    )


def get_cosine_schedule_with_warmup(optimizer, warmup_iters, total_iters):
    if isinstance(warmup_iters, (list, tuple)):
        lambdas = []
        for wi in warmup_iters:

            def make_lambda(w=wi):
                def lr_lambda(current_iter):
                    if current_iter < w:
                        return float(current_iter) / float(max(1, w))
                    progress = float(current_iter - w) / float(max(1, total_iters - w))
                    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

                return lr_lambda

            lambdas.append(make_lambda())
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
    else:

        def lr_lambda(current_iter):
            if current_iter < warmup_iters:
                return float(current_iter) / float(max(1, warmup_iters))
            progress = float(current_iter - warmup_iters) / float(
                max(1, total_iters - warmup_iters)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    distributed = local_rank >= 0
    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main = local_rank == 0
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True
    set_seed(cfg.get("manual_seed", 42))
    exp_root = cfg["path"]["experiments_root"]
    os.makedirs(exp_root, exist_ok=True)
    logger = get_logger(
        "OIRCFuse", log_file=os.path.join(exp_root, "train.log") if is_main else None
    )
    writer = SummaryWriter(os.path.join(exp_root, "tb")) if is_main else None
    train_cfg = cfg["train"]
    train_dataset = build_dataset(cfg, "train")
    val_dataset = build_dataset(cfg, "val") if "val" in cfg["datasets"] else None
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = (
            DistributedSampler(val_dataset, shuffle=False) if val_dataset else None
        )
    else:
        train_sampler = None
        val_sampler = None
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=True,
    )
    model = build_model(cfg).to(device)
    if is_main:
        logger.info(f"Model parameters: {count_parameters(model):,}")
    betas = train_cfg.get("betas", [0.9, 0.99])
    rel_param_names = {"rel_head", "refiner"}
    rel_params = []
    main_params = []
    for name, param in model.named_parameters():
        if any((rn in name for rn in rel_param_names)):
            rel_params.append(param)
        else:
            main_params.append(param)
    rel_lr = train_cfg.get("rel_lr", train_cfg["lr"])
    rel_warmup = train_cfg.get("rel_warmup_iter", train_cfg["warmup_iter"])
    rel_wd = train_cfg.get("rel_weight_decay", train_cfg.get("weight_decay", 0.0001))
    optimizer = torch.optim.AdamW(
        [
            {
                "params": main_params,
                "lr": train_cfg["lr"],
                "weight_decay": train_cfg.get("weight_decay", 0.0001),
            },
            {"params": rel_params, "lr": rel_lr, "weight_decay": rel_wd},
        ],
        betas=tuple(betas),
    )
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    loss_cfg = cfg.get("loss", {})
    curriculum_cfg = loss_cfg.get("curriculum", None)
    if curriculum_cfg and (not curriculum_cfg.get("enabled", True)):
        curriculum_cfg = None
    criterion = OIRCFuseObjective(
        w_rec=loss_cfg.get("reconstruction", 1.0),
        w_rel=loss_cfg.get("contribution_alignment", 0.0),
        w_temp=loss_cfg.get("temporal_consistency", 0.2),
        w_rel_temp=loss_cfg.get("temporal_contribution", 0.0),
        w_rel_smooth=loss_cfg.get("contribution_smoothness", 0.0),
        w_scale=loss_cfg.get("cross_scale_consistency", 0.0),
        w_res=loss_cfg.get("residual_regularization", 0.01),
        w_entropy=loss_cfg.get("contribution_entropy", 0.02),
        num_sources=cfg["network"].get("num_sources", 2),
        curriculum_cfg=curriculum_cfg,
        use_uncertainty=cfg["network"].get("use_attenuation", False),
    ).to(device)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, [train_cfg["warmup_iter"], rel_warmup], train_cfg["total_iter"]
    )
    use_amp = train_cfg.get("amp", True) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    raw_model = model.module if distributed else model
    ema = EMAModel(raw_model, decay=train_cfg.get("ema_decay", 0.999))
    start_iter = 0
    best_loss = float("inf")
    resume_path = cfg["path"].get("resume")
    if resume_path and os.path.exists(resume_path):
        ckpt = load_checkpoint(
            resume_path, map_location=f"cuda:{local_rank}" if distributed else "cpu"
        )
        raw_model.load_state_dict(extract_model_state(ckpt))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "ema_state_dict" in ckpt:
            ema_state = {k: v.to(device) for k, v in ckpt["ema_state_dict"].items()}
            ema.load_state_dict(ema_state)
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_iter = ckpt.get("iteration", 0)
        best_loss = ckpt.get("best_loss", float("inf"))
        if is_main:
            logger.info(f"Resumed from iteration {start_iter}")
    grad_clip = train_cfg.get("grad_clip", 1.0)
    total_iter = train_cfg["total_iter"]
    log_freq = train_cfg.get("log_freq", 100)
    val_freq = train_cfg.get("val_freq", 5000)
    save_freq = train_cfg.get("save_freq", 10000)
    data_iter = iter(train_loader)
    current_iter = start_iter
    t_start = time.time()
    if is_main:
        logger.info(f"Starting training from iter {start_iter} to {total_iter}")
    rel_grad_cfg = curriculum_cfg

    def get_rel_grad_scale(it):
        if rel_grad_cfg is None:
            return 1.0
        start = rel_grad_cfg.get("rel_start_iter", 5000)
        end = rel_grad_cfg.get("rel_full_iter", 15000)
        if it < start:
            return 0.0
        if it >= end:
            return 1.0
        progress = (it - start) / (end - start)
        return 0.5 * (1 - math.cos(math.pi * progress))

    rec_ema = None
    ema_decay = train_cfg.get("rec_ema_decay", 0.95)
    while current_iter < total_iter:
        try:
            batch = next(data_iter)
        except StopIteration:
            if distributed:
                train_sampler.set_epoch(current_iter)
            data_iter = iter(train_loader)
            batch = next(data_iter)
        sources = batch["sources"].to(device)
        clean = batch.get("clean", None)
        if clean is not None:
            clean = clean.to(device)
        else:
            clean = sources.mean(dim=1, keepdim=True).expand_as(sources).mean(dim=1)
        optimizer.zero_grad(set_to_none=True)
        rgs = get_rel_grad_scale(current_iter)
        with autocast(enabled=use_amp):
            outputs = model(sources, rel_grad_scale=rgs)
            losses = criterion(outputs, clean, sources)
            total_loss = losses["total"]
        scaler.scale(total_loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(raw_model)
        current_iter += 1
        criterion.update_weights(current_iter)
        if is_main and current_iter % log_freq == 0:
            elapsed = time.time() - t_start
            throughput = log_freq / elapsed
            lr_now = optimizer.param_groups[0]["lr"]
            lr_rel = optimizer.param_groups[1]["lr"]
            R0 = outputs["R"][0]
            per_sample_mean_R = R0[:, 0].mean(dim=(2, 3, 4))
            mean_R = per_sample_mean_R.mean().item()
            std_R = per_sample_mean_R.std().item()
            mean_R_deviation = (per_sample_mean_R - 0.5).abs().mean().item()
            entropy = (
                -(R0.clamp(1e-07) * R0.clamp(1e-07).log()).sum(dim=1).mean().item()
            )
            rec_raw = losses["rec"].item()
            if rec_ema is None:
                rec_ema = rec_raw
            else:
                rec_ema = ema_decay * rec_ema + (1 - ema_decay) * rec_raw
            log_str = f"iter {current_iter}/{total_iter} | loss={total_loss.item():.4f} rec={rec_raw:.4f}(ema={rec_ema:.4f}) rel={losses['rel'].item():.4f} temp={losses['temp'].item():.4f} rel_temp={losses['rel_temp'].item():.4f} rel_smooth={losses['rel_smooth'].item():.4f} | lr={lr_now:.2e} lr_rel={lr_rel:.2e} w_rel={criterion.w_rel:.3f} w_ent={criterion.w_entropy:.3f} rgs={rgs:.2f} mean_R={mean_R:.3f} std_R={std_R:.3f} entropy={entropy:.3f} speed={throughput:.1f} it/s"
            logger.info(log_str)
            writer.add_scalar("loss/total", total_loss.item(), current_iter)
            writer.add_scalar("loss/rec", losses["rec"].item(), current_iter)
            writer.add_scalar("loss/rel", losses["rel"].item(), current_iter)
            writer.add_scalar("loss/temp", losses["temp"].item(), current_iter)
            writer.add_scalar("loss/rel_temp", losses["rel_temp"].item(), current_iter)
            writer.add_scalar(
                "loss/rel_smooth", losses["rel_smooth"].item(), current_iter
            )
            writer.add_scalar("loss/scale", losses["scale"].item(), current_iter)
            writer.add_scalar("loss/res", losses["res"].item(), current_iter)
            writer.add_scalar("loss/entropy", losses["entropy"].item(), current_iter)
            writer.add_scalar("train/lr", lr_now, current_iter)
            writer.add_scalar("train/lr_rel", lr_rel, current_iter)
            writer.add_scalar("train/w_rel_effective", criterion.w_rel, current_iter)
            writer.add_scalar(
                "train/w_rel_temp_effective", criterion.w_rel_temp, current_iter
            )
            writer.add_scalar("train/mean_R", mean_R, current_iter)
            writer.add_scalar("train/reliability_entropy", entropy, current_iter)
            t_start = time.time()
        if is_main and current_iter % save_freq == 0:
            ckpt_state = {
                "iteration": current_iter,
                "model_state_dict": raw_model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_loss": best_loss,
                "config": cfg,
            }
            save_checkpoint(ckpt_state, os.path.join(exp_root, "latest.pth"))
            save_checkpoint(
                ckpt_state, os.path.join(exp_root, f"iter_{current_iter:06d}.pth")
            )
            logger.info(f"Checkpoint saved at iter {current_iter}")
        if val_dataset is not None and is_main and (current_iter % val_freq == 0):
            vis_cfg = cfg.get("visualization", {})
            val_loss = validate(
                model,
                val_dataset,
                criterion,
                device,
                use_amp,
                vis_cfg=vis_cfg,
                current_iter=current_iter,
                exp_root=exp_root,
            )
            logger.info(f"Validation loss: {val_loss:.4f}")
            writer.add_scalar("val/loss", val_loss, current_iter)
            if val_loss < best_loss:
                best_loss = val_loss
                ckpt_state = {
                    "iteration": current_iter,
                    "model_state_dict": raw_model.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "best_loss": best_loss,
                    "config": cfg,
                }
                save_checkpoint(ckpt_state, os.path.join(exp_root, "best.pth"))
                logger.info(f"Best model saved (loss={best_loss:.4f})")
    if is_main:
        logger.info("Training complete.")
        if writer:
            writer.close()
    if distributed:
        dist.destroy_process_group()


@torch.no_grad()
def validate(
    model,
    val_dataset,
    criterion,
    device,
    use_amp,
    vis_cfg=None,
    current_iter=0,
    exp_root=".",
    max_batches=20,
):
    model.eval()
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=2)
    total_loss = 0.0
    count = 0
    vis_enabled = vis_cfg and vis_cfg.get("enabled", False)
    if vis_enabled:
        vis_dir = Path(vis_cfg.get("save_dir", f"{exp_root}/vis"))
        vis_dir.mkdir(parents=True, exist_ok=True)
        max_samples = vis_cfg.get("max_samples", 4)
        frame_idx = vis_cfg.get("frame_idx", [0, 2, 4])
        saved_samples = 0
    for i, batch in enumerate(val_loader):
        if max_batches is not None and i >= max_batches:
            break
        sources = batch["sources"].to(device)
        clean = batch.get("clean", None)
        if clean is not None:
            clean = clean.to(device)
        else:
            clean = sources.mean(dim=1, keepdim=True).expand_as(sources).mean(dim=1)
        vis_rgb = batch.get("vis_rgb", None)
        if vis_rgb is not None:
            vis_rgb = vis_rgb.to(device)
        with autocast(enabled=use_amp):
            outputs = model(sources)
            losses = criterion(outputs, clean, sources)
        total_loss += losses["total"].item()
        count += 1
        if vis_enabled and saved_samples < max_samples:
            _save_visualization(
                outputs, sources, vis_rgb, vis_dir, current_iter, i, frame_idx=frame_idx
            )
            saved_samples += 1
    model.train()
    return total_loss / max(count, 1)


def _save_visualization(
    outputs: dict,
    sources: torch.Tensor,
    vis_rgb: torch.Tensor,
    vis_dir: Path,
    iter_idx: int,
    batch_idx: int,
    frame_idx: list = None,
):
    if frame_idx is None:
        frame_idx = [0, 2, 4]
    fused = outputs["fused"]
    R = outputs.get("R", [None, None, None])[0]
    B, T, C, H, W = fused.shape
    for b in range(min(B, 2)):
        save_dir = vis_dir / f"iter{iter_idx:06d}_batch{batch_idx}_sample{b}"
        save_dir.mkdir(parents=True, exist_ok=True)
        for t in frame_idx:
            if t >= T:
                continue
            if C == 1:
                fused_np = fused[b, t, 0].cpu().numpy()
                fused_np = np.nan_to_num(fused_np, nan=0.0, posinf=1.0, neginf=0.0)
                if vis_rgb is not None:
                    fused_np = _restore_color(fused_np, vis_rgb[b, t].cpu().numpy())
                fused_np = (fused_np * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(fused_np).save(save_dir / f"fused_t{t}.png")
            else:
                fused_np = fused[b, t].permute(1, 2, 0).cpu().numpy()
                fused_np = np.nan_to_num(fused_np, nan=0.0, posinf=1.0, neginf=0.0)
                fused_np = (fused_np * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(fused_np).save(save_dir / f"fused_t{t}.png")
            for m in range(sources.shape[1]):
                if sources.shape[3] == 1:
                    src_np = sources[b, m, t, 0].cpu().numpy()
                else:
                    src_np = sources[b, m, t].permute(1, 2, 0).cpu().numpy()
                src_np = np.nan_to_num(src_np, nan=0.0, posinf=1.0, neginf=0.0)
                src_np = (src_np * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(src_np).save(save_dir / f"source{m}_t{t}.png")
            if R is not None and R.shape[1] > 1:
                for m in range(R.shape[1]):
                    R_slice = R[b, m, t, 0].cpu().numpy()
                    if np.any(np.isfinite(R_slice)):
                        rel_map = R_slice
                        rel_colored = _apply_colormap(rel_map)
                        Image.fromarray(rel_colored).save(
                            save_dir / f"rel_source{m}_t{t}.png"
                        )


def _restore_color(y_fused: np.ndarray, rgb_source: np.ndarray) -> np.ndarray:
    import cv2

    if rgb_source.shape[0] == 3:
        rgb_source = rgb_source.transpose(1, 2, 0)
    y_8 = (y_fused * 255).astype(np.uint8)
    src_8 = (rgb_source * 255).astype(np.uint8)
    ycbcr = cv2.cvtColor(src_8, cv2.COLOR_RGB2YCrCb)
    ycbcr[:, :, 0] = y_8
    rgb_restored = cv2.cvtColor(ycbcr, cv2.COLOR_YCrCb2RGB)
    return rgb_restored.astype(np.float32) / 255.0


def _apply_colormap(data: np.ndarray) -> np.ndarray:
    data = np.nan_to_num(data, nan=0.5, posinf=1.0, neginf=0.0)
    d_min, d_max = (data.min(), data.max())
    if d_max - d_min < 1e-08:
        data = np.full_like(data, 0.5)
    else:
        data = (data - d_min) / (d_max - d_min)
    H, W = data.shape
    cmap = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 1.0],
            [0.0, 0.5, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 1.0, 0.5],
            [1.0, 1.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    idx = data * (len(cmap) - 1)
    idx_f = np.floor(idx).astype(int)
    idx_c = np.ceil(idx).astype(int).clip(0, len(cmap) - 1)
    w = idx - idx_f
    colored = cmap[idx_f] * (1 - w[..., None] + 1e-08) + cmap[idx_c] * w[..., None]
    return (colored * 255).astype(np.uint8)


if __name__ == "__main__":
    main()
