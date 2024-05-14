import torch
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

def cal_sisnr(orig: torch.Tensor, recon: torch.Tensor, device):
    si_snr = ScaleInvariantSignalNoiseRatio().to(device=device)
    return si_snr(recon, orig)