"""Audio for the map makers: how a song is decoded and turned into the
spectrogram the models read. The same settings and functions the models were
trained with; a release file records these settings and refuses a runtime
whose settings differ."""
SAMPLE_RATE = 24000
HOP = 240            # 10 ms
N_FFT = 2048
N_MELS = 96
FMIN, FMAX = 20, 12000


def load_audio(audio_path):
    """A song as the models hear it: decoded by librosa, the channels
    averaged to mono, resampled to SAMPLE_RATE."""
    import librosa
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    return y


def mel_of(y):
    """Log-mel frames (float16) of mono samples at SAMPLE_RATE, and the seconds."""
    import librosa
    import numpy as np
    m = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0)
    return np.log(m + 1e-6).T.astype(np.float16), len(y) / SAMPLE_RATE


def mel(audio_path):
    return mel_of(load_audio(audio_path))
