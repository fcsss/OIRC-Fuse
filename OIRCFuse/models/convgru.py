import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRUCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        pad = kernel_size // 2
        self.conv_gates = nn.Conv2d(
            input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=pad
        )
        self.conv_candidate = nn.Conv2d(
            input_dim + hidden_dim, hidden_dim, kernel_size, padding=pad
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x, h], dim=1)
        gates = torch.sigmoid(self.conv_gates(combined))
        reset_gate, update_gate = gates.chunk(2, dim=1)
        combined_r = torch.cat([x, reset_gate * h], dim=1)
        candidate = torch.tanh(self.conv_candidate(combined_r))
        h_new = (1 - update_gate) * h + update_gate * candidate
        return h_new


class BidirectionalConvGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.forward_gru = ConvGRUCell(input_dim, hidden_dim, kernel_size)
        self.backward_gru = ConvGRUCell(input_dim, hidden_dim, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        h_fwd = torch.zeros(B, self.hidden_dim, H, W, device=x.device, dtype=x.dtype)
        h_bwd = torch.zeros(B, self.hidden_dim, H, W, device=x.device, dtype=x.dtype)
        fwd_states = []
        for t in range(T):
            h_fwd = self.forward_gru(x[:, t], h_fwd)
            fwd_states.append(h_fwd)
        bwd_states = [None] * T
        for t in range(T - 1, -1, -1):
            h_bwd = self.backward_gru(x[:, t], h_bwd)
            bwd_states[t] = h_bwd
        output = []
        for t in range(T):
            combined = torch.cat([fwd_states[t], bwd_states[t]], dim=1)
            output.append(combined)
        return torch.stack(output, dim=1)
