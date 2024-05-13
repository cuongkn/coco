from pystoi import stoi
import torch

from src.utils.audio.process import resample_audio


def cal_stoi(orig: torch.Tensor, recon: torch.Tensor, sr: int):
    if sr != 16000:
        orig = resample_audio(orig, sr, 16000)
        recon = resample_audio(recon, sr, 16000)
    return stoi(orig, recon, sr, extended=False)
