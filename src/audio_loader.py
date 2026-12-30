import librosa
import numpy as np

def load_audio(filepath, sr=22050):
    y, sr = librosa.load(filepath, sr=sr)
    # Normalize audio
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    return y, sr
