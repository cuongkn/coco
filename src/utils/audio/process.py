from pathlib import Path
import random
from typing import List, Optional, Union
import julius
import torch
import torchaudio
from torchaudio.functional import resample
import math
import torch.nn.functional as F


def save_audio(wav: torch.Tensor, path: Union[Path, str],
               sample_rate: int, rescale: bool = False):
    limit = 0.99
    mx = wav.abs().max()
    if rescale:
        wav = wav * min(limit / mx, 1)
    else:
        wav = wav.clamp(-limit, limit)
    torchaudio.save(str(path), wav, sample_rate=sample_rate, encoding='PCM_S', bits_per_sample=16)


def preprocess_audio(wav: torch.Tensor, target_channels: int, target_sr: int, old_sr: int, max_duration: float) -> torch.Tensor:
    wav = normalize_audio(wav)
    wav = convert_audio_channels(wav, target_channels=target_channels)
    wav = resample_audio(wav, old_sr=old_sr, target_sr=target_sr)
    wav = clip_audio(wav, max_duration=max_duration, target_sr=target_sr)
    return wav

    
def convert_audio_channels(wav: torch.Tensor, target_channels: int) -> torch.Tensor:
    """
    Args:
        wav: C, T
        target_channels: target channels
    Returns:
        torch.Tensor: downmixed or unchanged audio wave C, T
    """
    assert wav.shape[-2] in [1, 2], "Audio must be mono or stereo."
    src_channels, length = wav.shape
    if src_channels == target_channels:
        pass
    elif target_channels == 1:
        wav = wav.mean(dim=-2, keepdim=True)
    elif target_channels == 2:
        wav = wav.expand(target_channels, length)
    else:
        raise RuntimeError(f"Impossible to convert from {src_channels} to {target_channels}")
    return wav


def resample_audio(wav: torch.Tensor, old_sr: int, target_sr: int) -> torch.Tensor:
    """Convert audio to new sample rate."""
    wav = julius.resample_frac(wav, old_sr, target_sr)
    # wav = resample(wav, old_sr, target_sr)
    return wav


def clip_audio(wav: torch.Tensor, max_duration: float, target_sr: int) -> torch.Tensor:
    max_length = int(max_duration * target_sr)
    if wav.shape[-1] > max_length:
        start = random.randint(0, wav.shape[-1] - max_length - 1)
        end = start + max_length
        return wav[:, start:end]
    else:
        wav = F.pad(wav, (0, max_length-wav.shape[-1]), 'constant')
        # ans = torch.zeros(1, max_length)
        # ans[:, wav.shape[-1]] = wav
        return wav 


def split_bands_audio(wav: torch.Tensor, n_bands: int, target_sr: int) -> torch.Tensor:
    filter = julius.SplitBands(sample_rate=target_sr, n_bands=n_bands)
    return filter(wav)


def merge_bands_audio(split: torch.Tensor) -> torch.Tensor:
    merge = torch.zeros(torch.Size([1, 64000]))
    for band in split:
        merge += band
    return merge


def normalize_loudness(wav: torch.Tensor, sample_rate: int, loudness_headroom_db: float = 14,
                       loudness_compressor: bool = False, energy_floor: float = 2e-3):
    """Normalize an input signal to a user loudness in dB LKFS.
    Audio loudness is defined according to the ITU-R BS.1770-4 recommendation.

    Args:
        wav (torch.Tensor): Input multichannel audio data.
        sample_rate (int): Sample rate.
        loudness_headroom_db (float): Target loudness of the output in dB LUFS.
        loudness_compressor (bool): Uses tanh for soft clipping.
        energy_floor (float): anything below that RMS level will not be rescaled.
    Returns:
        torch.Tensor: Loudness normalized output data.
    """
    energy = wav.pow(2).mean().sqrt().item()
    if energy < energy_floor:
        return wav
    transform = torchaudio.transforms.Loudness(sample_rate)
    input_loudness_db = transform(wav).item()
    # calculate the gain needed to scale to the desired loudness level
    delta_loudness = -loudness_headroom_db - input_loudness_db
    gain = 10.0 ** (delta_loudness / 20.0)
    output = gain * wav
    if loudness_compressor:
        output = torch.tanh(output)
    assert output.isfinite().all(), (input_loudness_db, wav.pow(2).mean().sqrt())
    return output


def normalize_audio(wav: torch.Tensor, normalize: bool = True,
                    strategy: str = 'peak', peak_clip_headroom_db: float = 1,
                    rms_headroom_db: float = 18, loudness_headroom_db: float = 14,
                    loudness_compressor: bool = False,
                    sample_rate: Optional[int] = None,
                    stem_name: Optional[str] = None) -> torch.Tensor:
    """Normalize the audio according to the prescribed strategy (see after).

    Args:
        wav (torch.Tensor): Audio data.
        normalize (bool): if `True` (default), normalizes according to the prescribed
            strategy (see after). If `False`, the strategy is only used in case clipping
            would happen.
        strategy (str): Can be either 'clip', 'peak', or 'rms'. Default is 'peak',
            i.e. audio is normalized by its largest value. RMS normalizes by root-mean-square
            with extra headroom to avoid clipping. 'clip' just clips.
        peak_clip_headroom_db (float): Headroom in dB when doing 'peak' or 'clip' strategy.
        rms_headroom_db (float): Headroom in dB when doing 'rms' strategy. This must be much larger
            than the `peak_clip` one to avoid further clipping.
        loudness_headroom_db (float): Target loudness for loudness normalization.
        loudness_compressor (bool): If True, uses tanh based soft clipping.
        sample_rate (int): Sample rate for the audio data (required for loudness).
        stem_name (str, optional): Stem name for clipping logging.
    Returns:
        torch.Tensor: Normalized audio.
    """
    scale_peak = 10 ** (-peak_clip_headroom_db / 20)
    scale_rms = 10 ** (-rms_headroom_db / 20)
    if strategy == 'peak':
        rescaling = (scale_peak / wav.abs().max())
        if normalize or rescaling < 1:
            wav = wav * rescaling
    elif strategy == 'clip':
        wav = wav.clamp(-scale_peak, scale_peak)
    elif strategy == 'rms':
        mono = wav.mean(dim=0)
        rescaling = scale_rms / mono.pow(2).mean().sqrt()
        if normalize or rescaling < 1:
            wav = wav * rescaling
    elif strategy == 'loudness':
        assert sample_rate is not None, "Loudness normalization requires sample rate."
        wav = normalize_loudness(wav, sample_rate, loudness_headroom_db, loudness_compressor)
    else:
        assert wav.abs().max() < 1
        assert strategy == '' or strategy == 'none', f"Unexpected strategy: '{strategy}'"
    return wav


def get_extra_padding_for_conv1d(x: torch.Tensor, kernel_size: int, stride: int,
                                 padding_total: int = 0) -> int:
    """See `pad_for_conv1d`."""
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


def pad_for_conv1d(x: torch.Tensor, kernel_size: int, stride: int, padding_total: int = 0):
    """Pad for a convolution to make sure that the last window is full.
    Extra padding is added at the end. This is required to ensure that we can rebuild
    an output of the same length, as otherwise, even with padding, some time steps
    might get removed.
    For instance, with total padding = 4, kernel size = 4, stride = 2:
        0 0 1 2 3 4 5 0 0   # (0s are padding)
        1   2   3           # (output frames of a convolution, last 0 is never used)
        0 0 1 2 3 4 5 0     # (output of tr. conv., but pos. 5 is going to get removed as padding)
            1 2 3 4         # once you removed padding, we are missing one time step !
    """
    extra_padding = get_extra_padding_for_conv1d(x, kernel_size, stride, padding_total)
    return F.pad(x, (0, extra_padding))
