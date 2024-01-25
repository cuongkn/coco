from pathlib import Path
import torch
import os
from torch.utils.data import Dataset, ConcatDataset
from torchaudio.datasets import COMMONVOICE


class CommonVoiceDataset(Dataset):
    def __init__(self, type: str, data_dir: str = 'data/CommonVoice/') -> Dataset:
        super().__init__()

        self.data_dir = data_dir

        assert type in ["train", "test", "dev", "invalidated", "validated", "other"]
        self.type = type

        audio_dir = 'commonvoice-' + type + '/'
        self.prepare_data(audio_dir=audio_dir)

        self.sr = self.dataset[0][1]

    def prepare_data(self, audio_dir) -> None:
        download = self.type + '.tsv'
        directory = os.path.join(self.data_dir, audio_dir)
        if not os.path.exists(directory):
            Path(directory).mkdir(parents=True, exist_ok=True)

        self.dataset = COMMONVOICE(root=directory, tsv=download)
    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        return self.dataset[index][0][0]


if __name__ == "__main__":
    dataset = CommonVoiceDataset(type="test")
    an_item = dataset[2]
    print(an_item)