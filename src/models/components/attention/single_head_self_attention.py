import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.attention.attention_block import SingleHeadAttentionBlock


class SingleHeadSelfAttention(nn.Module):
    def __init__(self, channels: int, n_layers: int, n_heads: int = 0) -> nn.Module:
        super().__init__()
        self.sa = nn.Sequential(
            *(SingleHeadAttentionBlock(channels=channels) for _ in range(n_layers))
        )

    def forward(self, x: torch.Tensor):
        out = self.sa(x)
        # because: Warning: Grad strides do not match bucket view strides
        out = out.contiguous()
        return out