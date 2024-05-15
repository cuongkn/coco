from typing import List
import rootutils
import torch
from torch.utils.data import Dataset, ConcatDataset, random_split
import torchaudio

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.commonvoice import CommonVoiceDataset
from src.data.components.libri import LibriDataset
from src.data.components.musdb import MUSDBDataset
from src.data.components.nsynth import NsynthDataset
from src.utils.audio.process import *
from src.utils.audio.stft import STFTWrapper


class AudioDataset(Dataset):
    def __init__(
            self,
            type: str,
            target_sample_hz: int = 16000,
            target_channels: int = 1,
            max_duration: float = 1,
            n_bands: int = 4        
        ) -> Dataset:
        super().__init__()
        assert type in ["train", "val", "test"]
        self.type = type
        self.target_sample_hz = target_sample_hz
        self.target_channels = target_channels
        self.max_duration = max_duration
        self.n_bands = n_bands

        self.data = self.prepare_data()


    def prepare_data(self):
        if self.type == "train":
            libri_train_clean_100 = LibriDataset(type="train-clean-100")
            musdb_train = MUSDBDataset(type="train")
            nsynth_train = NsynthDataset(type="train")
            # commonvoice_train = CommonVoiceDataset(type="train")

            data = ConcatDataset(datasets=[libri_train_clean_100, musdb_train, nsynth_train])

        elif self.type == "val":
            libri_dev_clean = LibriDataset(type="dev-clean")
            nsynth_val = NsynthDataset(type="valid")
            # commonvoice_val = CommonVoiceDataset(type="valid")
            musdb_val_test = MUSDBDataset(type="test")
            musdb_split_val_test = [0.8, 0.2]
            val_len = int(len(musdb_val_test) * musdb_split_val_test[0])
            test_len = len(musdb_val_test) - val_len

            musdb_val, _ = random_split(
                    dataset=musdb_val_test,
                    lengths=[val_len, test_len],
                    generator=torch.Generator().manual_seed(42),
                )
            
            data = ConcatDataset(datasets=[libri_dev_clean, musdb_val, nsynth_val])

            
        elif self.type == "test":
            libri_test_clean = LibriDataset(type="test-clean")
            nsynth_test = NsynthDataset(type="test")
            # commonvoice_test = CommonVoiceDataset(type="test")
            musdb_val_test = MUSDBDataset(type="test")
            musdb_split_val_test = [0.8, 0.2]
            val_len = int(len(musdb_val_test) * musdb_split_val_test[0])
            test_len = len(musdb_val_test) - val_len

            _, musdb_test = random_split(
                    dataset=musdb_val_test,
                    lengths=[val_len, test_len],
                    generator=torch.Generator().manual_seed(42),
                )
            
            data = ConcatDataset(datasets=[libri_test_clean, musdb_test, nsynth_test])

        return data

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        original_wav, original_sr = self.data[index]
        new_wav = preprocess_audio(
            original_wav, 
            target_channels=self.target_channels, 
            target_sr=self.target_sample_hz, 
            old_sr=original_sr, 
            max_duration=self.max_duration
        )

        split = split_bands_audio(new_wav, n_bands=self.n_bands, target_sr=self.target_sample_hz)

        objects = (
            # {"original_sr": original_sr}, 
            {"target_sr": self.target_sample_hz}, 
            # {"max_duration": self.max_duration},
            # original_wav,
            {"normalized_audio": new_wav},
            {"band_1": split[0]},
            {"band_2": split[1]},
            {"band_3": split[2]},
            {"band_4": split[3]},
        )

        return objects
        
if __name__ == "__main__":
    ds = AudioDataset(type="train")
    ds = AudioDataset(type="val")
    ds = AudioDataset(type="test")
    
    # l = ds.__len__()
    # for i in range(l):
    #     objects = ds.__getitem__(i)
    #     if objects[0]["target_sr"] != 16000:
    #         print(i)
    # print(l)
    # objects = ds.__getitem__(567)
    # print(objects[1]["target_sr"])
