import torch
import torch.nn as nn


class WaveCompression(nn.Module):
    def __init__(
            self,
            index: int, 
            encoder: nn.Module,
            decoder: nn.Module,
            quantizer: nn.Module
        ) -> None:
        super().__init__()

        self.index = index
        self.encoder = encoder
        self.decoder = decoder
        self.quantizer = quantizer
    def forward(self, x: torch.Tensor):
        x = self.encoder(x)
        x, _, commit_losses, _ = self.quantizer(x)
        x = self.decoder(x)
        return x