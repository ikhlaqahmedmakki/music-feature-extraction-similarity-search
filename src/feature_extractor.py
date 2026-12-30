import librosa
import numpy as np
from src.audio_loader import load_audio

def extract_features(filepath):
    y, sr = load_audio(filepath)
    
    # Tempo (BPM)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
    else:
        tempo = float(tempo)
    
    # Spectral Centroid
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_cent_mean = float(np.mean(spec_cent))
    
    # Spectral Rolloff
    spec_roll = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spec_roll_mean = float(np.mean(spec_roll))
    
    # MFCC means (take 13 coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = [float(m) for m in np.mean(mfccs, axis=1)]
    
    # Chroma mean
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_means = [float(c) for c in np.mean(chroma, axis=1)]
    
    features = {
        "filename": filepath,
        "tempo": tempo,
        "spectral_centroid": spec_cent_mean,
        "spectral_rolloff": spec_roll_mean,
    }
    
    for i, val in enumerate(mfcc_means):
        features[f"mfcc_{i+1}"] = val
        
    for i, val in enumerate(chroma_means):
        features[f"chroma_{i+1}"] = val
        
    return features
