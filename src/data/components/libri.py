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

        self.dataset = self.prepare_data()
        self.sr = self.dataset[0][1]

    def prepare_data(self) -> None:
        sub = 'LibriTTS/' + self.type
        directory = os.path.join(self.data_dir, sub)

        if os.path.exists(directory):
            print(f"{self.type} is downloaded")
            dataset = LIBRITTS(root=os.path.join(self.data_dir, 'LibriTTS/'), url=self.type, folder_in_archive=self.type)

        else: 
            Path(directory).mkdir(parents=True, exist_ok=True)
            dataset = LIBRITTS(root=self.data_dir, download=True, url=self.type, folder_in_archive=self.type)

        return dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        return self.dataset[index][0], self.dataset[index][1]


if __name__ == "__main__":
    for type in ["train-clean-100", "dev-clean", "test-clean", "dev-other", "test-other"]:
        dataset = LibriDataset(type=type)
        an_item = dataset.__getitem__(0)
        print(an_item)
        print(len(an_item[0]))
        print(dataset.sr)
