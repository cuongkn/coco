import os
from pathlib import Path
from datasets import load_dataset
from torch.utils.data import Dataset, ConcatDataset
from torchaudio.datasets import VCTK_092


class VCTKDataset(Dataset):
    def __init__(
            self,
            data_dir: str = 'data/VCTK/'
        ) -> Dataset:
        super().__init__()

        self.data_dir = data_dir
        self.prepare_data()

    def prepare_data(self):
        if not os.path.exists(self.data_dir):
            Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        
        mic_id = ["mic1", "mic2"]
        self.dataset = ConcatDataset(
            datasets = [
                VCTK_092(root=self.data_dir, download=True, audio_ext='.wav', mic_id=mic) for mic in mic_id
            ]
        ) 
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        return self.dataset[index]
    
if __name__ == "__main__":
    dataset = VCTKDataset()
    an_item = dataset[0]
    print(an_item)