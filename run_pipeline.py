import os
import pandas as pd
from scripts.generate_audio import generate_tracks
from src.feature_extractor import extract_features
from src.similarity import compute_similarity_matrix, get_top_similar

def main():
    audio_dir = "data/audio"
    if not os.path.exists(audio_dir) or not os.listdir(audio_dir):
        print("Audio files missing. Generating synthetic audio...")
        generate_tracks()
    
    tracks = sorted([os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.endswith(".wav")])
    if not tracks:
        raise RuntimeError("No audio tracks found!")
        
    print(f"Extracting features for {len(tracks)} tracks...")
    feature_list = []
    for track in tracks:
        feats = extract_features(track)
        feature_list.append(feats)
        
    os.makedirs("reports", exist_ok=True)
    df = pd.DataFrame(feature_list)
    df.to_csv("reports/features.csv", index=False)
    print("Saved features to reports/features.csv")
    
    sim_df = compute_similarity_matrix(df)
    sim_df.to_csv("reports/similarity_matrix.csv")
    print("Saved similarity matrix to reports/similarity_matrix.csv")
    
    print("\n--- Top Similar Tracks ---")
    for track in df['filename']:
        top = get_top_similar(sim_df, track, top_n=2)
        print(f"Track: {track}")
        for neighbor, score in top:
            print(f"  -> {neighbor} (similarity: {score:.4f})")

if __name__ == "__main__":
    main()
