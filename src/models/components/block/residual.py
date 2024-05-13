from typing import Any, Dict, List
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


from src.models.components.conv.activation import Snake1d
from src.models.components.conv.conv import StreamableConv1d


class ResidualBlockConv1d(nn.Module):
    def __init__(self, 
            channels: int,
            kernel_sizes: List[int] = [7, 1],
            dilations: List[int] = [1, 1],
            pad_mode: str = 'reflect', 
            compress: int = 2, 
            true_skip: bool = True
        ) -> None:
        """Residual block from SEANet model.

        Args:
            channels: dim of channels
            dilations (list): List of dilations for the convolutions.
            pad_mode (str): Padding mode for the convolutions.
            compress (int): Reduced dimensionality in residual branches (from Demucs v3).
            true_skip (bool): Whether to use true skip connection or a simple
                (streamable) convolution as the skip connection.
        """
        super().__init__()
        assert len(kernel_sizes) == len(dilations), 'Number of kernel sizes should match number of dilations'
        hidden = channels // compress
        block = []
        for i, (kernel_size, dilation) in enumerate(zip(kernel_sizes, dilations)):
            in_chs = channels if i == 0 else hidden
            out_chs = channels if i == len(kernel_sizes) - 1 else hidden
            block += [
                Snake1d(in_chs),
                weight_norm(StreamableConv1d(in_chs, out_chs, kernel_size=kernel_size, dilation=dilation, pad_mode=pad_mode))
            ]
        self.block = nn.Sequential(*block)

        self.shortcut: nn.Module
        if true_skip:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = StreamableConv1d(channels, channels, kernel_size=1, pad_mode=pad_mode)
    def forward(self, x):
        return self.shortcut(x) + self.block(x)


class ResidualBlockConv2d(nn.Module):
    def __init__(
            self, 
            in_channels: int,
            out_channels: int = None,
            drop_rate: float = 0.1,
            d_t_emb: int = None
        ) -> nn.Module:
        """
        in_channels: number of input channels
        out_channels: number of out channels. defaults to `in_channels.
        drop_rate: parameter of dropout layer
        d_t_emb: the size of timestep embeddings if not None. defaults to None
        """
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
            
        if d_t_emb is not None:
            # Time step embeddings
            self.emb_layers = nn.Sequential(
                nn.SiLU(),
                nn.Linear(in_features=d_t_emb, out_features=out_channels),
            )
        
        # Normalization and convolution in input layer
        self.in_layers = nn.Sequential(
            nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels=in_channels,
                      out_channels=out_channels,
                      kernel_size=3,
                      padding=1),
        )

        # Normalization and convolution in output layers
        self.out_layers = nn.Sequential(
            nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True),
            nn.SiLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Conv2d(in_channels=out_channels,
                      out_channels=out_channels,
                      kernel_size=3,
                      padding=1),
        )

        # `channels` to `out_channels` mapping layer for residual connection
        if out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(in_channels=in_channels,
                                             out_channels=out_channels,
                                             kernel_size=1)
            
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor = None):
        """
        x: is the input feature map with shape `[batch_size, channels, height, width]`
        t_emb: is the time step embeddings of shape `[batch_size, d_t_emb]`. defaults to None
        """

        # Normalization and convolution in input layers
        out = self.in_layers(x)

        if t_emb is not None:
            # Time step embeddings
            t_emb = self.emb_layers(t_emb).type(out.dtype)
            # Add time step embeddings
            out = out + t_emb[:, :, None, None]

        # Normalization and convolution in output layers
        out = self.out_layers(out)

        # Add skip connection
        return self.skip_connection(x) + out

