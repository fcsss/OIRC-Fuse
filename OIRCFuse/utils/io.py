import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Optional


def read_image(
    path: str, grayscale: bool = False, normalize: str = "auto"
) -> np.ndarray:
    path = str(path)
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = _normalize_image(img, normalize)
        return img[:, :, np.newaxis]
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 2:
        img_norm = _normalize_image(img, normalize)
        return np.stack([img_norm, img_norm, img_norm], axis=-1)
    if img.shape[2] == 1:
        img_norm = _normalize_image(img[:, :, 0], normalize)
        return np.stack([img_norm, img_norm, img_norm], axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = _normalize_image(img, normalize)
    return img


def _normalize_image(img: np.ndarray, mode: str = "auto") -> np.ndarray:
    if mode == "auto":
        if img.dtype == np.uint8:
            return img.astype(np.float32) / 255.0
        elif img.dtype == np.uint16:
            return img.astype(np.float32) / 65535.0
        elif np.issubdtype(img.dtype, np.floating):
            return _percentile_normalize(img)
        else:
            return img.astype(np.float32) / 255.0
    elif mode == "uint8":
        return img.astype(np.float32) / 255.0
    elif mode == "uint16":
        return img.astype(np.float32) / 65535.0
    elif mode == "percentile":
        return _percentile_normalize(img.astype(np.float32))
    return img.astype(np.float32) / 255.0


def _percentile_normalize(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    p1 = np.percentile(img, 1)
    p99 = np.percentile(img, 99)
    eps = 1e-07
    return np.clip((img - p1) / (p99 - p1 + eps), 0, 1)


def save_image(img, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().clamp(0, 1).numpy()
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = img.transpose(1, 2, 0)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    img = (img * 255.0).round().astype(np.uint8)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif img.shape[2] == 1:
        img = img[:, :, 0]
    cv2.imwrite(str(path), img)


def save_heatmap(data: np.ndarray, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img_uint8 = (np.clip(data, 0, 1) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(img_uint8, cv2.COLORMAP_JET)
    cv2.imwrite(str(path), colored)


def list_image_files(directory: str, extensions: Optional[tuple] = None) -> list[Path]:
    if extensions is None:
        extensions = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = [f for f in directory.iterdir() if f.suffix.lower() in extensions]
    files.sort()
    return files
