import os
import numpy as np
from scipy.io import wavfile

def generate_tracks():
    np.random.seed(42)
    os.makedirs("data/audio", exist_ok=True)
    sample_rate = 22050
    duration = 6.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # 6 tracks with different frequencies and tempos
    # Track 1 & 2: Similar low frequency drone / chord
    # Track 3 & 4: Medium frequency
    # Track 5 & 6: High frequency / rhythm
    configs = [
        ("track_1.wav", 220, 4),
        ("track_2.wav", 225, 4),
        ("track_3.wav", 440, 6),
        ("track_4.wav", 445, 6),
        ("track_5.wav", 880, 8),
        ("track_6.wav", 890, 8),
    ]

    for filename, freq, mod_freq in configs:
        # Generate carrier wave with some modulation
        audio = 0.5 * np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(2 * np.pi * (freq * 1.5) * t)
        envelope = 0.5 * (1 + np.sin(2 * np.pi * mod_freq * t))
        audio = audio * envelope
        
        # Add slight noise
        audio += 0.05 * np.random.normal(size=audio.shape)
        
        # Normalize to 16-bit PCM range
        audio = np.int16(audio / np.max(np.abs(audio)) * 32767)
        
        filepath = os.path.join("data/audio", filename)
        wavfile.write(filepath, sample_rate, audio)
        print(f"Generated {filepath}")

if __name__ == "__main__":
    generate_tracks()
