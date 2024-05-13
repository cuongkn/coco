import json
from pathlib import Path
import tarfile
import requests
import torch
import os
from torch.utils.data import Dataset, ConcatDataset
from torchaudio.datasets import COMMONVOICE
from tqdm import tqdm


class CommonVoiceDataset(Dataset):
    def __init__(
            self, 
            type: str,
            data_dir: str = 'data/CommonVoice/'
        ) -> Dataset:
        super().__init__()

        self.data_dir = data_dir
        assert type in ["train", "valid", "test"]
        self.type = type

        if self.type == "train":
            self.tsv = ["train",  "invalidated", "validated", "other"]
        elif self.type == "valid":
            self.tsv = ["dev"]
        elif self.type == "test":
            self.tsv = ["test"]
        
        self.dataset = self.prepare_data()

        self.sr = self.dataset[0][1]

    def prepare_data(self):
        api = "https://commonvoice.mozilla.org/api/v1/bucket/dataset/cv-corpus-1%2Fen.tar.gz"
        url = json.loads(requests.request("GET", api).text)['url']

        download = "en.tar"
        directory = os.path.join(self.data_dir, download)

        if os.path.exists(self.data_dir):
            print(f"File {download} is downloaded")

        else:
            Path(self.data_dir).mkdir(parents=True, exist_ok=True)

            print(f"Downloading {download}")
            response = requests.get(url, stream=True)
            total_size_in_bytes= int(response.headers.get('content-length', 0))
            print(total_size_in_bytes)
            block_size = 1024 #1 Kibibyte
            progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)

            with open(directory, 'wb') as file:
                for data in response.iter_content(block_size):
                    progress_bar.update(len(data))
                    file.write(data)
            progress_bar.close()

            if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
                print("ERROR, something went wrong")

            print(f"Extracting {download}")
            file = tarfile.open(directory)
            # extracting file to current directory
            file.extractall(self.data_dir)
            file.close()
            print("Done")

        dataset = ConcatDataset(
            datasets=[
                COMMONVOICE(root=self.data_dir, tsv=str(element+'.tsv')) for element in self.tsv
            ]
        )
        return dataset
    
    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index][0], self.dataset[index][1]


if __name__ == "__main__":
    ds = CommonVoiceDataset(type="test")
    l = ds.__len__()
    print(l)
    print(ds.sr)
    an_item = ds.__getitem__(0)
    print(an_item)
    