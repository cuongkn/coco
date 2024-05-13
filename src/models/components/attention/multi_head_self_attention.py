import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.attention.attention_block import MultiHeadAttentionBlock, SingleHeadAttentionBlock


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, channels: int, n_layers: int, n_heads: int) -> nn.Module:
        super().__init__()
        self.sa = nn.Sequential(
            *(MultiHeadAttentionBlock(channels=channels, n_heads=n_heads) for _ in range(n_layers))
        )
    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        x = x.view(b,c,-1).swapaxes(1,2).contiguous()
        x = self.sa(x)
        x = x.swapaxes(2,1).contiguous().view(b,c,h,w)
        # because: Warning: Grad strides do not match bucket view strides
        return x