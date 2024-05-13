from .commonvoice import CommonVoiceDataset
from .libri import LibriDataset
from .nsynth import NsynthDataset
from .musdb import MUSDBDataset
from .vctk import VCTKDataset
from torch.utils.data import Dataset


Audios = {
    "commonvoice": CommonVoiceDataset,
    "libri": LibriDataset,
    "nsynth": NsynthDataset,
    "musdb": MUSDBDataset,
    "vctk": VCTKDataset
}

def init_dataset(name: str) -> Dataset:
    avai_dataset = list(Audios.keys())
    if name not in avai_dataset:
        raise ValueError('Invalid attention name. Received "{}", '
                         'but expected to be one of {}'.format(name, avai_dataset))
    return Audios[name]