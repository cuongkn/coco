from pesq import pesq_batch
import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


from src.utils.audio.process import resample_audio

def get_mean(numbers):
    mean = sum(numbers) / len(numbers)
    return mean
def cal_pesq(orig, recon, sr: int):
    nb_pesq_scores = pesq_batch(sr, orig, recon, 'nb')
    wb_pesq_scores = pesq_batch(sr, orig, recon, 'wb')

    return (get_mean(nb_pesq_scores) + get_mean(wb_pesq_scores))/2

if __name__ == "__main__":
    x = torch.Tensor(32,16000).numpy()
    y = torch.Tensor(32,16000).numpy()
    print(cal_pesq(x,y,16000))