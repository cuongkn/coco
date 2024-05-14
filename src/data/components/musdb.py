import glob
from pathlib import Path
from typing import Union
import torch
import os
from torch.utils.data import Dataset, ConcatDataset
import torchaudio
from torchaudio.datasets import MUSDB_HQ


class MUSDBDataset(Dataset):
    def __init__(self, type: str, data_dir: str = 'data/MUSDB/') -> Dataset:
        super().__init__()

        self.data_dir = data_dir

        assert type in ["train", "test"]
        self.type = type

        self.audio_dir = "musdb18hq/" + self.type

        self.prepare_data()

        self.dataset = glob.glob(os.path.join(self.data_dir, self.audio_dir, '**/*.wav'), recursive=True)
        _, self.sr = torchaudio.load(self.dataset[0])

    def prepare_data(self):        
        if os.path.exists(os.path.join(self.data_dir, self.audio_dir)):
            print(f"{self.type} dataset is downloaded")
            return

        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        
        sources = ["bass", "drums", "other", "mixture", "vocals"]
        _ = ConcatDataset(
            datasets = [
                MUSDB_HQ(subset=self.type, root=self.data_dir, download=True, sources=source) for source in sources
            ]
        ) 
        

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        wav, sr = torchaudio.load(self.dataset[index])
        return wav, sr
if __name__ == "__main__":
    dataset = MUSDBDataset(type="train")
    an_item = dataset[9][0]
    print(an_item.shape)
    print(dataset.sr)
    print(an_item)