import torch
import torch.nn.functional as F


def rgb_to_gray(img: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor([0.2989, 0.587, 0.114], device=img.device, dtype=img.dtype)
    shape = [1] * (img.ndim - 3) + [3, 1, 1]
    weights = weights.view(*shape)
    return (img * weights).sum(dim=-3, keepdim=True)


def sobel_filter(img: torch.Tensor) -> torch.Tensor:
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=img.dtype, device=img.device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=img.dtype, device=img.device
    ).view(1, 1, 3, 3)
    B, C, H, W = img.shape
    img_flat = img.view(B * C, 1, H, W)
    gx = F.conv2d(img_flat, sobel_x, padding=1)
    gy = F.conv2d(img_flat, sobel_y, padding=1)
    grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-08)
    return grad.view(B, C, H, W)
