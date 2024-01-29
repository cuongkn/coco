import glob
import os
from pathlib import Path
import tarfile
import requests
from torch.utils.data import Dataset
import torchaudio
from tqdm import tqdm


class NsynthDataset(Dataset):
    def __init__(
            self, 
            type: str,
            data_dir: str = 'data/Nsynth/' 
        ) -> Dataset:
        super().__init__()

        self.data_dir = data_dir
        self.type = type

        if type in ['train', 'valid', 'test']: 
            audio_dir = 'nsynth-' + type + '/audio' #data/Nsynth/nsynth-train/audio/*.wav
        else:
            assert False, "attribute `type` must be 'train', 'valid' or 'test'"
        
        self.prepare_data()
        self.files = glob.glob(os.path.join(self.data_dir, audio_dir, "*.wav"))
        _, self.sr = torchaudio.load(self.files[0])

    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, index):
        wav, _ = torchaudio.load(self.files[index])
        return wav
    
    def prepare_data(self):
        download = self.type + ".tar.gz"
        directory = os.path.join(self.data_dir, download)
        url = f"http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-{self.type}.jsonwav.tar.gz"

        if os.path.exists(self.data_dir):
            print(f"File {download} is downloaded")
            return
        
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        print(f"Downloading {download}")
        response = requests.get(url, stream=True)
        total_size_in_bytes= int(response.headers.get('content-length', 0))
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
        
if __name__ == "__main__":
    for type_data in ['train', 'valid', 'test']:
        dataset = NsynthDataset(type=type_data)
        an_item = dataset[0]
        print(an_item)
        print(f'type of each item: {type(an_item)}')
        print(f'len of each item: {len(an_item)}')
        print(f'shape of first element in item: {an_item[0].shape}') # (1, 64000)
        print(f'value of the second element in item: {an_item[1]}') # 16000

