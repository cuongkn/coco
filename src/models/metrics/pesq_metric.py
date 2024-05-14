from pesq import pesq as p
import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


from src.utils.audio.process import resample_audio


def cal_pesq(orig, recon, sr: int):
    if sr != 16000:
        orig = resample_audio(orig, sr, 16000)
        recon = resample_audio(recon, sr, 16000)
    nb_pesq_scores = p(16000, orig, recon, 'nb')
    wb_pesq_scores = p(16000, orig, recon, 'wb')

    return (nb_pesq_scores + wb_pesq_scores)/2

if __name__ == "__main__":
    x = torch.Tensor(1,16000).squeeze(0).numpy()
    y = torch.Tensor(1,16000).squeeze(0).numpy()
    print(cal_pesq(x,y,16000))