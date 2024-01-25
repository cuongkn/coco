import os
from datasets import load_dataset
from torch.utils.data import Dataset


class VCTKDataset(Dataset):
    def __init__(
            self,
            type: str = "train",
            data_dir: str = 'data/VCTK/'
        ) -> Dataset:
        super().__init__()

        self.data_dir = data_dir
        self.type = type        

        if type == "train":
            audio_dir = 'vctk-' + type + '/audio'
        else:
            raise ValueError("Unsupported type. Only 'train' is supported for VCTKDataset.")
    
        self.vctk = load_dataset("vctk", split="train", data_dir=os.path.join(self.data_dir, audio_dir))
    
    def __len__(self):
        return len(self.vctk)
    
    def __getitem__(self, index):
        return self.vctk[index]
    
if __name__ == "__main__":
    dataset = VCTKDataset(type="train")
    an_item = dataset[0]
    print(an_item)