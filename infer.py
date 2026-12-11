from __future__ import annotations
from functools import lru_cache
import argparse
import json
import re
from pathlib import Path
import cv2
import numpy as np
import torch
from OIRCFuse.factory import build_model
from OIRCFuse.utils.checkpoint import extract_model_state, load_checkpoint

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(path: Path) -> list[object]:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split("(\\d+)", path.name)
    ]


def list_frames(root: Path) -> list[Path]:
    frames = sorted(
        (path for path in root.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_key,
    )
    if not frames:
        raise RuntimeError(f"No image frames found in {root}")
    return frames


def read_visible(path: Path) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read visible frame: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (gray.astype(np.float32) / 255.0, rgb)


def read_infrared(path: Path, shape: tuple[int, int]) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Cannot read infrared frame: {path}")
    if gray.shape != shape:
        gray = cv2.resize(gray, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return gray.astype(np.float32) / 255.0


def restore_visible_chroma(fused_y: np.ndarray, visible_rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(visible_rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = np.clip(np.rint(fused_y * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def centered_indices(index: int, length: int, window_size: int) -> list[int]:
    radius = window_size // 2
    return [
        min(max(index + offset, 0), length - 1) for offset in range(-radius, radius + 1)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--visible", type=Path, required=True, help="Visible-frame directory"
    )
    parser.add_argument(
        "--infrared", type=Path, required=True, help="Infrared-frame directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "weights" / "oirc.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument(
        "--grayscale", action="store_true", help="Do not restore visible chroma"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.window_size < 3 or args.window_size % 2 == 0:
        raise ValueError("--window-size must be an odd integer >= 3")
    if args.device.startswith("cuda") and (not torch.cuda.is_available()):
        raise RuntimeError(f"CUDA is unavailable; cannot use {args.device}")
    checkpoint = load_checkpoint(str(args.checkpoint), map_location="cpu")
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise RuntimeError("Checkpoint does not contain its network configuration")
    model = build_model(config)
    state = extract_model_state(checkpoint, use_ema=True)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model = model.to(device).eval()
    visible_paths = list_frames(args.visible)
    infrared_paths = list_frames(args.infrared)
    if len(visible_paths) != len(infrared_paths):
        raise RuntimeError(
            f"Frame-count mismatch: visible={len(visible_paths)}, infrared={len(infrared_paths)}"
        )

    @lru_cache(maxsize=args.window_size)
    def read_pair(index):
        gray, rgb = read_visible(visible_paths[index])
        return (gray, rgb, read_infrared(infrared_paths[index], gray.shape))

    args.output.mkdir(parents=True, exist_ok=True)
    center = args.window_size // 2
    for index, visible_path in enumerate(visible_paths):
        indices = centered_indices(index, len(visible_paths), args.window_size)
        visible_window = np.stack([read_pair(i)[0] for i in indices])
        infrared_window = np.stack([read_pair(i)[2] for i in indices])
        sources = np.stack([visible_window, infrared_window])[:, :, None]
        inputs = torch.from_numpy(sources).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, enabled=device.type == "cuda"
        ):
            fused_y = model(inputs)["fused"][0, center, 0].float().cpu().numpy()
        if args.grayscale:
            output = np.clip(np.rint(fused_y * 255.0), 0, 255).astype(np.uint8)
        else:
            output = restore_visible_chroma(fused_y, read_pair(index)[1])
            output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(args.output / f"{visible_path.stem}.png"), output):
            raise OSError(f"Could not save output for {visible_path.name}")
        if (index + 1) % 25 == 0 or index + 1 == len(visible_paths):
            print(f"[{index + 1}/{len(visible_paths)}] {visible_path.name}", flush=True)
    metadata = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_iteration": checkpoint.get("iteration"),
        "window_size": args.window_size,
        "edge_policy": "replicate",
        "color_restoration": "none" if args.grayscale else "fused Y + visible Cr/Cb",
        "visible_sequence": args.visible.name,
        "infrared_sequence": args.infrared.name,
        "frames": len(visible_paths),
    }
    (args.output / "inference_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
