import hashlib
from io import BytesIO

import torch
from pathlib import Path
from typing import Optional
from collections import OrderedDict


def save_checkpoint(state: dict, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    path = Path(path)
    if path.is_file():
        return torch.load(str(path), map_location=map_location, weights_only=True)

    parts = sorted(path.parent.glob(f"{path.name}.part[0-9][0-9]"))
    if not parts:
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checksums = (path.parent / "SHA256SUMS").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in checksums)}
    with BytesIO() as buffer:
        for part in parts:
            buffer.write(part.read_bytes())
        if hashlib.sha256(buffer.getbuffer()).hexdigest() != expected.get(path.name):
            raise ValueError(f"Incomplete or invalid checkpoint parts: {path}")
        buffer.seek(0)
        return torch.load(buffer, map_location=map_location, weights_only=True)


def extract_model_state(checkpoint: dict, use_ema: bool = False) -> OrderedDict:
    if use_ema and "ema_state_dict" in checkpoint:
        state_dict = checkpoint["ema_state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    cleaned = OrderedDict()
    for k, v in state_dict.items():
        key = k.replace("module.", "")
        cleaned[key] = v
    return cleaned


def load_model_weights(
    model: torch.nn.Module, path: str, use_ema: bool = False, strict: bool = True
) -> None:
    ckpt = load_checkpoint(path)
    state_dict = extract_model_state(ckpt, use_ema=use_ema)
    model.load_state_dict(state_dict, strict=strict)
