import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import Optional
from OIRCFuse.utils.io import read_image


class PairedVideoDataset(Dataset):
    def __init__(
        self,
        vis_root: str,
        ir_root: str,
        clip_len: int = 5,
        patch_size: int = 128,
        augment: bool = True,
    ):
        super().__init__()
        self.clip_len = clip_len
        self.patch_size = patch_size
        self.augment = augment
        vis_root = Path(vis_root)
        ir_root = Path(ir_root)
        self.sequences = []
        for vis_seq_dir in sorted(vis_root.iterdir()):
            if not vis_seq_dir.is_dir():
                continue
            ir_seq_dir = ir_root / vis_seq_dir.name
            if not ir_seq_dir.is_dir():
                continue
            vis_frames = sorted(
                [
                    f
                    for f in vis_seq_dir.iterdir()
                    if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
                ]
            )
            ir_frames = sorted(
                [
                    f
                    for f in ir_seq_dir.iterdir()
                    if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
                ]
            )
            if len(vis_frames) >= clip_len and len(ir_frames) == len(vis_frames):
                self.sequences.append((vis_frames, ir_frames))
        if len(self.sequences) == 0:
            raise RuntimeError(
                f"No valid paired sequences found. VIS: {vis_root}, IR: {ir_root}"
            )
        print(f"Loaded {len(self.sequences)} paired IR/VIS sequences")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        vis_frames, ir_frames = self.sequences[idx]
        num_frames = len(vis_frames)
        start = np.random.randint(0, num_frames - self.clip_len + 1)
        vis_selected = vis_frames[start : start + self.clip_len]
        ir_selected = ir_frames[start : start + self.clip_len]
        vis_tensors = []
        vis_rgb_tensors = []
        for fp in vis_selected:
            img = read_image(str(fp))
            img_gray = (
                0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
            )
            img_tensor = torch.from_numpy(img_gray).unsqueeze(0)
            vis_tensors.append(img_tensor)
            vis_rgb_tensors.append(torch.from_numpy(img.transpose(2, 0, 1)))
        vis_clip = torch.stack(vis_tensors, dim=0)
        vis_rgb_clip = torch.stack(vis_rgb_tensors, dim=0)
        ir_tensors = []
        for fp in ir_selected:
            img = read_image(str(fp))
            if len(img.shape) == 2 or img.shape[-1] == 1:
                if len(img.shape) == 3:
                    img = img[:, :, 0]
                img_gray = img
            else:
                img_gray = (
                    0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
                )
            img_tensor = torch.from_numpy(img_gray).unsqueeze(0)
            ir_tensors.append(img_tensor)
        ir_clip = torch.stack(ir_tensors, dim=0)
        if self.augment:
            vis_clip, ir_clip = self._augment_pair(vis_clip, ir_clip)
            _, _, H, W = vis_clip.shape
            if H >= self.patch_size and W >= self.patch_size:
                top = np.random.randint(0, H - self.patch_size + 1)
                left = np.random.randint(0, W - self.patch_size + 1)
                vis_rgb_clip = vis_rgb_clip[
                    :, :, top : top + self.patch_size, left : left + self.patch_size
                ]
            if np.random.rand() > 0.5:
                vis_rgb_clip = vis_rgb_clip.flip(dims=[-1])
            if np.random.rand() > 0.5:
                vis_rgb_clip = vis_rgb_clip.flip(dims=[-2])
            if np.random.rand() > 0.5:
                vis_rgb_clip = vis_rgb_clip.flip(dims=[0])
        else:
            vis_clip, ir_clip, vis_rgb_clip = self._resize_to_fit_with_rgb(
                vis_clip, ir_clip, vis_rgb_clip
            )
        sources = torch.stack([vis_clip, ir_clip], dim=0)
        return {"clean": vis_clip, "sources": sources, "vis_rgb": vis_rgb_clip}

    def _augment_pair(self, vis_clip, ir_clip):
        T, C, H, W = vis_clip.shape
        if H >= self.patch_size and W >= self.patch_size:
            top = np.random.randint(0, H - self.patch_size + 1)
            left = np.random.randint(0, W - self.patch_size + 1)
            vis_clip = vis_clip[
                :, :, top : top + self.patch_size, left : left + self.patch_size
            ]
            ir_clip = ir_clip[
                :, :, top : top + self.patch_size, left : left + self.patch_size
            ]
        if np.random.rand() > 0.5:
            vis_clip = vis_clip.flip(dims=[-1])
            ir_clip = ir_clip.flip(dims=[-1])
        if np.random.rand() > 0.5:
            vis_clip = vis_clip.flip(dims=[-2])
            ir_clip = ir_clip.flip(dims=[-2])
        if np.random.rand() > 0.5:
            vis_clip = vis_clip.flip(dims=[0])
            ir_clip = ir_clip.flip(dims=[0])
        return (vis_clip, ir_clip)

    def _resize_to_fit(self, vis_clip, ir_clip):
        T, C, H, W = vis_clip.shape
        target_h, target_w = (480, 640)
        target_ratio = target_w / target_h
        current_ratio = W / H
        if current_ratio > target_ratio:
            new_w = int(H * target_ratio)
            start_w = (W - new_w) // 2
            vis_clip = vis_clip[:, :, :, start_w : start_w + new_w]
            ir_clip = ir_clip[:, :, :, start_w : start_w + new_w]
        elif current_ratio < target_ratio:
            new_h = int(W / target_ratio)
            start_h = (H - new_h) // 2
            vis_clip = vis_clip[:, :, start_h : start_h + new_h, :]
            ir_clip = ir_clip[:, :, start_h : start_h + new_h, :]
        vis_clip = F.interpolate(
            vis_clip, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        ir_clip = F.interpolate(
            ir_clip, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        return (vis_clip, ir_clip)

    def _resize_to_fit_with_rgb(self, vis_clip, ir_clip, vis_rgb_clip):
        T, C, H, W = vis_clip.shape
        target_h, target_w = (480, 640)
        target_ratio = target_w / target_h
        current_ratio = W / H
        if current_ratio > target_ratio:
            new_w = int(H * target_ratio)
            start_w = (W - new_w) // 2
            vis_clip = vis_clip[:, :, :, start_w : start_w + new_w]
            ir_clip = ir_clip[:, :, :, start_w : start_w + new_w]
            vis_rgb_clip = vis_rgb_clip[:, :, :, start_w : start_w + new_w]
        elif current_ratio < target_ratio:
            new_h = int(W / target_ratio)
            start_h = (H - new_h) // 2
            vis_clip = vis_clip[:, :, start_h : start_h + new_h, :]
            ir_clip = ir_clip[:, :, start_h : start_h + new_h, :]
            vis_rgb_clip = vis_rgb_clip[:, :, start_h : start_h + new_h, :]
        vis_clip = F.interpolate(
            vis_clip, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        ir_clip = F.interpolate(
            ir_clip, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        vis_rgb_clip = F.interpolate(
            vis_rgb_clip,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        return (vis_clip, ir_clip, vis_rgb_clip)

    def _sync_random_crop(self, vis_clip, ir_clip):
        T, C, H, W = vis_clip.shape
        if not self.augment:
            vis_clip, ir_clip = self._resize_to_fit(vis_clip, ir_clip)
        elif H >= self.patch_size and W >= self.patch_size:
            top = np.random.randint(0, H - self.patch_size + 1)
            left = np.random.randint(0, W - self.patch_size + 1)
            vis_clip = vis_clip[
                :, :, top : top + self.patch_size, left : left + self.patch_size
            ]
            ir_clip = ir_clip[
                :, :, top : top + self.patch_size, left : left + self.patch_size
            ]
        return (vis_clip, ir_clip)
