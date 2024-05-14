from batch_pystoi import stoi
import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils.audio.process import resample_audio


def cal_stoi(orig, recon, sr: int):
    # if sr != 16000:
    #     orig = resample_audio(orig, sr, 16000)
    #     recon = resample_audio(recon, sr, 16000)
    return stoi(orig, recon, sr, extended=False).mean()

if __name__ == "__main__":
    x = torch.rand(32,16000).numpy()
    y = torch.rand(32,16000).numpy()
    print(cal_stoi(x,y,16000))
