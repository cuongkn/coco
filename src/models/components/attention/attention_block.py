import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadAttentionBlock(nn.Module):
    def __init__(self, channels: int) -> nn.Module:
        super().__init__()

        self.norm = nn.Sequential(
            nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True),
            nn.SiLU(inplace=True)
        )

        # Query, Key, Value mappings
        self.q = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        # Final convolution layer
        self.proj_out = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        # Attention scaling factor for score matrix
        self.scale = channels**-0.5

    def forward(self, x: torch.Tensor):
        """
        x: is the tensor of shape `[batch_size, channels, height, width]`
        """
        # Normalize
        x_norm = self.norm(x)

        # Get query, key and vector embeddings
        q = self.q(x_norm)
        k = self.k(x_norm)
        v = self.v(x_norm)

        # Reshape to query, key and vector embeddings from
        # `[batch_size, channels, height, width]` to
        # `[batch_size, channels, height * width]`
        b, c, h, w = x.shape
        q = q.view(b, c, h * w)
        k = k.view(b, c, h * w)
        v = v.view(b, c, h * w)

        # Compute $\underset{seq}{softmax}\Bigg(\frac{Q K^\top}{\sqrt{d_{key}}}\Bigg)$
        attn = torch.einsum('bci, bcj->bij', q, k) * self.scale
        attn = F.softmax(attn, dim=2)

        # Compute $\underset{seq}{softmax}\Bigg(\frac{Q K^\top}{\sqrt{d_{key}}}\Bigg)V$
        out = torch.einsum('bij, bcj->bci', attn, v)

        # because: Warning: Grad strides do not match bucket view strides
        out = out.contiguous()

        # Reshape back to `[batch_size, channels, height, width]`
        out = out.view(b, c, h, w)

        # Final convolution layer
        out = self.proj_out(out)

        # Add skip connection
        return x + out

class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, channels: int, n_heads: int) -> nn.Module:
        super().__init__()
        self.mha = nn.MultiheadAttention(channels, n_heads, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
    
    def forward(self, x: torch.Tensor):
        # b, c, h*w = x.shape
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value