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
            # type 
            data_dir: str = 'data/CommonVoice/'
        ) -> Dataset:
        super().__init__()

        self.data_dir = data_dir

        # assert type in ["train", "test", "dev", "invalidated", "validated", "other"]
        # self.type = type

        # audio_dir = 'commonvoice-' + type 

        self.prepare_data()

        # self.sr = self.dataset[0][1]

    def prepare_data(self) -> None:
        url = "https://storage.googleapis.com/common-voice-prod-prod-datasets/cv-corpus-1/en.tar.gz?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=gke-prod%40moz-fx-common-voice-prod.iam.gserviceaccount.com%2F20240125%2Fauto%2Fstorage%2Fgoog4_request&X-Goog-Date=20240125T150232Z&X-Goog-Expires=43200&X-Goog-SignedHeaders=host&X-Goog-Signature=9ab0cff3e425eda32b876ce6be54c605292216b77776fde961c54cfa0659365dfac748acdc8951a1078348f23745db061d2b98bc3751b0d45e40895682d8853e04880bd35242b6a7842dcba17d19f58918f55595bae67c96671511e8fbdd3836a1d0bbe8beddafb01afa48c630372ba3dcd49ce3b8c4a90150512656469c4ab717576cd4b34dbf8d76de01a2bcb9f703b71b564cae45b95d16bc60df8c8159050962fa33a3a7b6e517452a145d33422a6b994cdfc35bf8c8d84cf34862ba3ae2558f74e4410cec26925dbbf4b14fb0f42c3874b6ac582e83d14918801d252de5a848f3dccb8f37d3f862bdb68af3f692a94d8845448275fa459206e3bc88237a"
        download = "en.tar"
        directory = os.path.join(self.data_dir, download)

        if os.path.exists(directory):
            print(f"File {download} is downloaded")
            return
        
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

        # self.dataset = COMMONVOICE(root=directory, tsv=download)
    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> torch.Tensor:
        return self.dataset[index][0][0]


if __name__ == "__main__":
    dataset = CommonVoiceDataset()
    an_item = dataset[0]
    print(an_item)