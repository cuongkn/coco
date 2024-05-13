from typing import List
import rootutils
import torch
import torch.nn as nn

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.block.residual import ResidualBlockConv1d
from src.models.components.conv.activation import Snake1d
from src.models.components.conv.conv import StreamableConv1d, StreamableConvTranspose1d


class WaveDecoder(nn.Module):
    def __init__(self, 
            in_channels: int = 1,
            base_channels: int = 32,
            z_channels: int = 128,
            n_layer_blocks: int = 3,
            channel_multipliers: List[int] = [2, 4, 8, 16],
            strides: List[int] = [2, 4, 5, 8],
            dilations: List[int] = [1, 3, 9],
            pad_mode: str = "reflect",
            true_skip: bool = True, 
            compress: int = 2
        ) -> None:
        super().__init__()

        strides = list(reversed(strides))
        channel_multipliers = list(reversed(channel_multipliers))

        self.block = [StreamableConv1d(
            z_channels, 
            base_channels * channel_multipliers[0], 
            kernel_size=7, 
            pad_mode=pad_mode
        )]

        for i in range(len(strides)):
            self.block += [
                Snake1d(channels=base_channels*channel_multipliers[i]),
                StreamableConvTranspose1d(
                    in_channels=base_channels*channel_multipliers[i],
                    out_channels=base_channels*channel_multipliers[i] // 2,
                    kernel_size=2*strides[i],
                    stride=strides[i]
                )
            ]
            for j in range(n_layer_blocks):
                self.block += [
                    ResidualBlockConv1d(
                        channels=base_channels*channel_multipliers[i] // 2,
                        kernel_sizes=[7, 1],
                        dilations=[dilations[j], 1],
                        pad_mode=pad_mode,
                        compress=compress,
                        true_skip=true_skip
                    )
                ]
            
        
        self.block += [
            Snake1d(channels=base_channels*channel_multipliers[-1] // 2),
            StreamableConv1d(
                    in_channels=base_channels*channel_multipliers[-1] // 2,
                    out_channels=in_channels,
                    kernel_size=7,
                    pad_mode=pad_mode
                ),
            nn.Tanh()
        ]

        self.block = nn.Sequential(*self.block)

    def forward(self, x: torch.Tensor):
        return self.block(x)

if __name__ == "__main__":
    x = torch.rand(1,128,441)
    decoder = WaveDecoder()
    y = decoder(x)
    print(y.shape)