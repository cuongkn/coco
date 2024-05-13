from typing import List
import torch
import torch.nn as nn

from src.models.components.attention import init_attention
from src.models.components.block import init_block


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: int = 32,
        z_channels: int = 32,
        block: str = "Residual",
        n_layer_blocks: int = 3,
        channel_multipliers: List[int] = [2, 4, 8, 16],
        attention: str = "MultiHeadSelfAttention",
        double_z: bool = False
        ) -> nn.Module:
        super().__init__()

        # Number of levels downSample
        levels = len(channel_multipliers)

        # Number of channels at each level
        channels_list = [channels * m for m in channel_multipliers]

        Block = init_block(block)
        Attention = init_attention(attention)

        