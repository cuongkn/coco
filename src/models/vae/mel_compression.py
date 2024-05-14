from einops import rearrange
import torch
import torch.nn as nn
import rootutils
from diffusers import AudioLDMPipeline

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.vae.distributions import DiagonalGaussianDistribution



class MelCompression(nn.Module):
    def __init__(
            self,
            quantizer: nn.Module
        ) -> None:
        super().__init__()

        vae = AudioLDMPipeline.from_pretrained("cvssp/audioldm-m-full").vae

        for param in vae.parameters():
            param.requires_grad = False

        self.vae = vae
        self.quantizer = quantizer

    def forward(self, x: torch.Tensor):
        x = self.vae.encoder(x.unsqueeze(0))
        moments = self.vae.quant_conv(x)
        moments = rearrange(moments, 'b h w c -> b c h w')
        b, c, h, w = moments.shape
        moments = moments.view(b, c, h*w)
        moments, _, commit_losses = self.quantizer(moments)
        moments = moments.view(b, c, h, w)
        moments = rearrange(moments, 'b c h w -> b h w c')
        posterior = DiagonalGaussianDistribution(moments)
        z = posterior.mode()
        z = self.vae.post_quant_conv(z)
        out = self.vae.decoder(z)
        return out, commit_losses