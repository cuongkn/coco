from typing import Any, Dict
import warnings
import rootutils
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.conv.norm import *
from src.models.components.conv.utils import *


class NormConv1d(nn.Module):
    """Wrapper around Conv1d and normalization applied to this conv
    to provide a uniform interface across normalization approaches.
    """
    def __init__(self, *args, norm: str = 'none',
                 norm_kwargs: Dict[str, Any] = {}, **kwargs):
        super().__init__()
        self.conv = apply_parametrization_norm(nn.Conv1d(*args, **kwargs), norm)
        self.norm = get_norm_module(self.conv, norm, **norm_kwargs)
        self.norm_type = norm

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        return x


class NormConv2d(nn.Module):
    """Wrapper around Conv2d and normalization applied to this conv
    to provide a uniform interface across normalization approaches.
    """
    def __init__(self, *args, norm: str = 'none', norm_kwargs: Dict[str, Any] = {}, **kwargs):
        super().__init__()
        self.conv = apply_parametrization_norm(nn.Conv2d(*args, **kwargs), norm)
        self.norm = get_norm_module(self.conv, norm=norm, **norm_kwargs)
        self.norm_type = norm

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        return x
    

class StreamableConv1d(nn.Module):
    """Conv1d with some builtin handling of asymmetric and normalization.
    """
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int,
                 kernel_size: int, 
                 stride: int = 1, 
                 dilation: int = 1,
                 groups: int = 1, 
                 bias: bool = True,
                 pad_mode: str = 'reflect'):
        super().__init__()
        # warn user on unusual setup between dilation and stride
        if stride > 1 and dilation > 1:
            warnings.warn("StreamableConv1d has been initialized with stride > 1 and dilation > 1"
                          f" (kernel_size={kernel_size} stride={stride}, dilation={dilation}).")
        self.conv = weight_norm(nn.Conv1d(
            in_channels, 
            out_channels, 
            kernel_size, 
            stride,
            dilation=dilation, 
            groups=groups, 
            bias=bias
        ))

        self.pad_mode = pad_mode

    def forward(self, x):
        B, C, T = x.shape
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        dilation = self.conv.dilation[0]
        kernel_size = (kernel_size - 1) * dilation + 1  # effective kernel size with dilations
        padding_total = kernel_size - stride
        extra_padding = get_extra_padding_for_conv1d(x, kernel_size, stride, padding_total)

        # Asymmetric padding required for odd strides
        padding_right = padding_total // 2
        padding_left = padding_total - padding_right
        x = pad1d(x, (padding_left, padding_right + extra_padding), mode=self.pad_mode)
        return self.conv(x)


class StreamableConvTranspose1d(nn.Module):
    """ConvTranspose1d with some builtin handling of asymmetric and normalization.
    """
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int,
                 kernel_size: int, 
                 stride: int = 1,
                 trim_right_ratio: float = 1.):
        super().__init__()
        self.convtr = weight_norm(nn.ConvTranspose1d(
            in_channels, 
            out_channels, 
            kernel_size, 
            stride, 
        ))

        self.trim_right_ratio = trim_right_ratio
        assert self.trim_right_ratio >= 0. and self.trim_right_ratio <= 1.

    def forward(self, x):
        kernel_size = self.convtr.kernel_size[0]
        stride = self.convtr.stride[0]
        padding_total = kernel_size - stride

        y = self.convtr(x)

        # We will only trim fixed padding. Extra padding from `pad_for_conv1d` would be
        # removed at the very end, when keeping only the right length for the output,
        # as removing it here would require also passing the length at the matching layer
        # in the encoder.
        
        # Asymmetric padding required for odd strides
        padding_right = padding_total // 2
        padding_left = padding_total - padding_right
        y = unpad1d(y, (padding_left, padding_right))
        return y

if __name__ == "__main__":
    x = torch.rand(1, 1, 88200)
    block = StreamableConv1d(1, 32, kernel_size=7, pad_mode="reflect")
    y = block(x)
    print(x.shape)
    print(y.shape)