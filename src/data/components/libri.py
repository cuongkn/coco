from pathlib import Path
import torch
import os
from torch.utils.data import Dataset, ConcatDataset
from torchaudio.datasets import LIBRITTS

class LibriDataset(Dataset):
    def __init__(self, type: str, data_dir: str = 'data/LibriTTS/') -> Dataset:
        super().__init__()

        self.data_dir = data_dir

        assert type in ["dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100", "train-clean-360", "train-other-500"]
        self.type = type

        audio_dir = 'libri-' + type + '/'
        self.prepare_data(audio_dir=audio_dir)

        self.sr = self.dataset[0][1]

    def prepare_data(self, audio_dir) -> None:
        directory = os.path.join(self.data_dir, audio_dir)
        if not os.path.exists(directory):
            Path(directory).mkdir(parents=True, exist_ok=True)

        self.dataset = LIBRITTS(root=directory, download=True, url=self.type, folder_in_archive='audio')

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        return self.dataset[index][0][0]


if __name__ == "__main__":
    dataset = LibriDataset(type="test-clean")
    an_item = dataset[2]
    print(len(an_item))