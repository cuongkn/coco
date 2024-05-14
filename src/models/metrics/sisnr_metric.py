import torch
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

def cal_sisnr(orig: torch.Tensor, recon: torch.Tensor, device):
    si_snr = ScaleInvariantSignalNoiseRatio().to(device=device)
    return si_snr(recon, orig)

if __name__ == "__main__":
    x = torch.rand(32,1,16000)
    y = torch.rand(32,1,16000)
    print(cal_sisnr(x,y,device="cpu"))