from pathlib import Path
import torch
import os
from torch.utils.data import Dataset, ConcatDataset
from torchaudio.datasets import MUSDB_HQ

class MUSDBDataset(Dataset):
    def __init__(self, type: str, data_dir: str = 'data/MUSDB/') -> Dataset:
        super().__init__()

        self.data_dir = data_dir

        assert type in ["train", "test"]
        self.type = type

        # audio_dir = 'libri-' + type + '/'
        self.prepare_data()

        self.sr = self.dataset[0][1]

    def prepare_data(self) -> None:        
        directory = os.path.join(self.data_dir, self.type)
        if not os.path.exists(directory):
            Path(directory).mkdir(parents=True, exist_ok=True)
        
        sources = ["bass", "drums", "other", "mixture", "vocals"]
        self.dataset = ConcatDataset(
            datasets = [
                MUSDB_HQ(root=directory, download=True, subset=self.type, sources=source) for source in sources
            ]
        ) 
        

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        return self.dataset[index][0][0]


if __name__ == "__main__":
    dataset = MUSDBDataset(type="test")
    an_item = dataset[0]
    print(len(an_item))