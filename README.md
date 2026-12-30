Music Feature Extraction Similarity Search extracts audio features and measures track similarity using machine learning.

This project uses Python to process audio data, compute quantitative features, and evaluate similarities.

## Features Extracted
- Tempo (BPM)
- Spectral centroid
- Spectral rolloff
- MFCC means
- Chroma means

## Similarity Search
- Normalizes features using Scikit-Learn.
- Computes cosine similarity across all tracks.
- Identifies the top two most similar tracks for any selected file.

## Tech Stack
- Python
- NumPy and SciPy
- Librosa
- Scikit-Learn
- Pandas
- Matplotlib

## How to Run
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline:
   ```bash
   python run_pipeline.py
   ```
4. Generate visualizations:
   ```bash
   python scripts/visualize.py
   ```

## Visualizations
Note audio is synthetic.

![Similarity Heatmap](images/similarity_heatmap.png)

![Feature Comparison](images/feature_comparison.png)
