import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

def compute_similarity_matrix(df):
    feature_cols = [col for col in df.columns if col != 'filename']
    X = df[feature_cols].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    sim_matrix = cosine_similarity(X_scaled)
    sim_df = pd.DataFrame(sim_matrix, index=df['filename'], columns=df['filename'])
    return sim_df

def get_top_similar(sim_df, track_name, top_n=2):
    if track_name not in sim_df.index:
        return []
    scores = sim_df.loc[track_name].drop(track_name)
    sorted_scores = scores.sort_values(ascending=False)
    return list(sorted_scores.head(top_n).items())
