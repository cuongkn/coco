import torch
import torch.nn as nn
import torch.nn.functional as F

class UpSample(nn.Module):
    """
    ### Up-sampling layer
    """

    def __init__(self, channels: int) -> None:
        """
        channels: number of channels
        """
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: input feature map: [batch_size, channels, height, width]

        """
        return self.conv(x)