import librosa
import librosa.display
import IPython.display as ipd
import matplotlib.pyplot as plt


def plot_mel_spectrogram(mel, target_sr):
    plt.figure(figsize=(25, 10))
    librosa.display.specshow(mel[0].numpy(), 
                            x_axis="time",
                            y_axis="mel", 
                            sr=target_sr)
    plt.colorbar(format="%+2.f")
    plt.show()
    
