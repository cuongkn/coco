from einops import rearrange
import torch
import torch.nn as nn


class WaveCompression(nn.Module):
    def __init__(
            self,
            encoder: nn.Module,
            decoder: nn.Module,
            quantizer: nn.Module
        ) -> None:
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.quantizer = quantizer
    def forward(self, x: torch.Tensor):
        x = self.encoder(x)
        x = rearrange(x, 'b c n -> b n c')
        x, _, commit_losses = self.quantizer(x)
        x = rearrange(x, 'b n c -> b c n')
        x = self.decoder(x)
        return x, commit_losses