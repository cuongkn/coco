from typing import Optional
import torch.nn as nn
import torch
from torchaudio.transforms import MelSpectrogram, Spectrogram, MelScale, InverseMelScale, GriffinLim
import torch.nn.functional as F

from src.utils.audio.process import pad_for_conv1d


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output


def spectral_de_normalize_torch(magnitudes):
    output = dynamic_range_decompression_torch(magnitudes)
    return output


class STFTWrapper:
    def __init__(
            self,
            x: torch.Tensor,
            sr: int = 16000,
            n_ffts: int = 1024,
            win_length: int = 1024,
            hop_length: int = 160,
            n_mels: int = 64,
            f_min: float = 0,
            f_max: float = 8000,
            normalized: bool = False,
            norm: str = "slaney",
            power = 1,
            mel_scale = "slaney"
        ):
        super().__init__()
        
        self.n_ffts = n_ffts
        self.hop_length = hop_length
        self.x = x
        
        self.spectrogram_transform = Spectrogram(
            hop_length=hop_length,
            win_length=win_length,
            n_fft=n_ffts,
            power=power,
            normalized=normalized,
            center=False
        )
        
        self.mel_scale = MelScale(
            sample_rate=sr,
            n_stft=n_ffts // 2 + 1,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            norm=norm,
            mel_scale=mel_scale
        )
        
        self.inverse_mel_cale = InverseMelScale(
            n_stft=n_ffts // 2 + 1,
            n_mels=n_mels,
            sample_rate=sr,
            f_min=f_min,
            f_max=f_max,
            norm=norm,
            mel_scale=mel_scale
        )
        
        self.griffinlim = GriffinLim(
            n_fft=n_ffts,
            power=power,
            length=len(self.x),
            hop_length=hop_length,
            n_iter=100
        )
        
    @property
    def spectrogram(self):
        x = self.x
        p = int((self.n_ffts - self.hop_length) // 2)
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = F.pad(x, (p, p), "reflect")
        x = pad_for_conv1d(x, self.n_ffts, self.hop_length)
        spec = self.spectrogram_transform(x)
        norm_spec = spectral_normalize_torch(spec)

        B, C, freqs, frame = spec.shape

        reshape_spec = spec.reshape(B, C * freqs, frame)
        reshape_norm_spec = norm_spec.reshape(B, C * freqs, frame)

        return spec, reshape_spec, reshape_norm_spec

    @property
    def mel_spectrogram(self):
        mel = self.mel_scale(self.spectrogram[0])
        mel = spectral_normalize_torch(mel)

        B, C, freqs, frame = mel.shape
        mel = mel.reshape(B, C * freqs, frame)

        return mel
    
    @property
    def inverse_spectrogram(self):
        mel = spectral_de_normalize_torch(self.mel_spectrogram)
        inverse_spec = self.inverse_mel_cale(mel)
        return inverse_spec
    
    @property
    def inverse_wav(self):
        spec = self.inverse_spectrogram
        wav = self.griffinlim(spec)
        return wav
    