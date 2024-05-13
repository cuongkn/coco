import torch
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

def cal_sisnr(orig: torch.Tensor, recon: torch.Tensor):
    si_snr = ScaleInvariantSignalNoiseRatio()
    return si_snr(recon, orig)