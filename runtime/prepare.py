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


# The songs the models learned from are mastered loud: their loud level
# (loud_level below) was 6.8 to 9.0, median 8.2, over 101 songs measured. A much
# quieter recording (a quiet master, a live or DJ recording with headroom) looks
# like near-silence to the models, and they can write next to nothing for it.
# match_level() changes a song's level as a gain on its audio would.
LEVEL_FLOOR = 6.8
LEVEL_TARGET = 8.2


def frame_power(m):
    """Each frame's total power: the log of the power summed over the mel
    bands, like a level meter (float64 array, one value per frame)."""
    import numpy as np
    frames = []
    for i in range(0, len(m), 65536):  # in pieces: a DJ set has hours of frames
        c = np.asarray(m[i:i + 65536], dtype=np.float64)
        top = c.max(axis=1, keepdims=True)
        frames.append(top[:, 0] + np.log(np.exp(c - top).sum(axis=1)))
    return np.concatenate(frames) if frames else np.zeros(0)


def loud_level(m):
    """How loud a song's loud passages are: the 90th percentile of its frame
    power. Total power, not the mean log value over the bands, so a song with
    nothing in its upper bands (a dark, soft mix) is not taken for a quiet one."""
    import numpy as np
    p = frame_power(m)
    return float(np.percentile(p, 90)) if len(p) else 0.0


def match_level(m, below=LEVEL_FLOOR, target=LEVEL_TARGET):
    """(float32 log-mel, gain applied in natural-log power units). A song whose
    loud level is under `below` is brought to `target` (below=inf: every song);
    others are returned unchanged. The gain is applied to the power under the
    log, so silence stays silence (the 1e-6 floor of mel_of)."""
    import numpy as np
    m = np.asarray(m, dtype=np.float32)
    level = loud_level(m)
    if level >= below or abs(level - target) < 0.01:
        return m, 0.0
    gain = 0.0
    # Near the floor a gain moves a value by less than its own size: settle
    # the level in a few steps.
    for _ in range(6):
        gain += target - level
        out = apply_gain(m, gain)
        level = loud_level(out)
        if abs(level - target) < 0.01:
            break
    return out, gain


def apply_gain(m, gain):
    """float32 log-mel frames with their power multiplied by exp(gain), under
    the log (silence stays at the 1e-6 floor). Element by element, so a slice
    of the result equals the result of the slice (the live writer relies on it)."""
    import numpy as np
    m = np.asarray(m, dtype=np.float32)
    return np.log(np.maximum(np.exp(m.astype(np.float64)) - 1e-6, 0.0) * np.exp(gain) + 1e-6).astype(np.float32)
