from einops import rearrange
import torch
import torch.nn as nn
from transformers import EncodecModel

class EncodecWaveCompression(nn.Module):
    def __init__(
            self, 
            quantizer: nn.Module
        ) -> None:
        super().__init__()

        self.encodec = EncodecModel.from_pretrained("facebook/encodec_24khz")
        for param in self.encodec.parameters():
            param.requires_grad = False
        self.quantizer = quantizer
        for param in self.quantizer.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor):
        x = self.encodec.encoder(x)
        x = rearrange(x, 'b c n -> b n c')
        x, _, commit_losses = self.quantizer(x)
        x = rearrange(x, 'b n c -> b c n')
        x = self.encodec.decoder(x)
        return x, commit_losses


