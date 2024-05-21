import time
import hydra
import rootutils
import statistics
from omegaconf import DictConfig
from transformers import EncodecModel
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.dataset import AudioDataset

@hydra.main(version_base=None,
            config_path="../configs",
            config_name="inference")
def my_app(cfg: DictConfig):
    model = EncodecModel.from_pretrained("facebook/encodec_24khz")
    model.eval()
    model.to(cfg.device)

    dataset = AudioDataset(type="test")
    l = dataset.__len__()

    sisnr = []
    for i in range(l):
        audio = dataset.__getitem__(i)[1]['normalized_audio'].to(cfg.device)
        reconstruct = model(audio.unsqueeze(0))
        sisnr.append(ScaleInvariantSignalNoiseRatio(audio, reconstruct))
    print("Mean SI-SNR: ", statistics.mean(sisnr))


if __name__ == "__main__":
    start_time = time.time()
    my_app()
    end_time = time.time()
    print('total time: ', (end_time - start_time) / 60)
