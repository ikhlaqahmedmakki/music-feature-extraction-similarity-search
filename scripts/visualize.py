import os
import pandas as pd
import matplotlib.pyplot as plt

def visualize():
    os.makedirs("images", exist_ok=True)
    
    # Load reports
    sim_path = "reports/similarity_matrix.csv"
    feat_path = "reports/features.csv"
    
    if not os.path.exists(sim_path) or not os.path.exists(feat_path):
        raise RuntimeError("Reports missing! Run run_pipeline.py first.")
        
    sim_df = pd.read_csv(sim_path, index_col=0)
    feat_df = pd.read_csv(feat_path)
    
    # 1. Similarity Heatmap
    plt.figure(figsize=(8, 6))
    plt.imshow(sim_df.values, cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Cosine Similarity')
    plt.title('Track Similarity Heatmap')
    plt.xticks(range(len(sim_df.columns)), [os.path.basename(c) for c in sim_df.columns], rotation=45, ha='right')
    plt.yticks(range(len(sim_df.index)), [os.path.basename(r) for r in sim_df.index])
    plt.tight_layout()
    heatmap_path = "images/similarity_heatmap.png"
    plt.savefig(heatmap_path)
    plt.close()
    print(f"Saved {heatmap_path}")
    
    # 2. Feature Comparison (Tempo vs Spectral Centroid)
    plt.figure(figsize=(8, 6))
    filenames = [os.path.basename(f) for f in feat_df['filename']]
    plt.scatter(feat_df['tempo'], feat_df['spectral_centroid'], color='purple', s=100)
    for i, txt in enumerate(filenames):
        plt.annotate(txt, (feat_df['tempo'][i], feat_df['spectral_centroid'][i]), fontsize=9, xytext=(5, 5), textcoords='offset points')
    plt.xlabel('Tempo (BPM)')
    plt.ylabel('Spectral Centroid Mean')
    plt.title('Feature Comparison: Tempo vs Spectral Centroid')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    feature_comp_path = "images/feature_comparison.png"
    plt.savefig(feature_comp_path)
    plt.close()
    print(f"Saved {feature_comp_path}")

if __name__ == "__main__":
    visualize()
