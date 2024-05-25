import time
import hydra
import rootutils
import statistics
from omegaconf import DictConfig
import torch
from transformers import EncodecModel
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.encodec.encodec_wave_compression import EncodecWaveCompression
from src.models.encodec_wave_compression_module import EncodecWaveCompressionModule
from src.data.dataset import AudioDataset

@hydra.main(version_base=None,
            config_path="../configs",
            config_name="inference")
def my_app(cfg: DictConfig):
    model = hydra.utils.instantiate(cfg.model)
    ckpt = torch.load(cfg.ckpt_path, map_location=torch.device(cfg.device))
    model.load_state_dict(state_dict=ckpt['state_dict'])

    model.eval()
    model.to(cfg.device)

    dataset = AudioDataset(type="test")
    l = dataset.__len__()
    audio = dataset.__getitem__(0)[1]['normalized_audio'].to(cfg.device)
    reconstruct = model(audio.unsqueeze(0))
    sisnr = ScaleInvariantSignalNoiseRatio(audio, reconstruct)

    print(sisnr)


if __name__ == "__main__":
    start_time = time.time()
    my_app()
    end_time = time.time()
    print('total time: ', (end_time - start_time) / 60)
