from pesq import pesq
import torch

from src.utils.audio.process import resample_audio


def cal_pesq(orig: torch.Tensor, recon: torch.Tensor, sr: int):
    if sr != 16000:
        orig = resample_audio(orig, sr, 16000)
        recon = resample_audio(recon, sr, 16000)
    nb_pesq_scores = pesq(16000, orig, recon, 'nb')
    wb_pesq_scores = pesq(16000, orig, recon, 'wb')

    return nb_pesq_scores, wb_pesq_scores