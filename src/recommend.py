import numpy as np
import pandas as pd
import pickle
from sklearn.cluster import KMeans

def train_kmeans(encoded_data_path, k=10):
    """
    Train KMeans clustering on encoded data and save model + cluster labels.
    """
    # Load encoded data (only numeric vectors)
    X = pd.read_csv(encoded_data_path).values

    # Train KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)

    # Save the trained model
    pickle.dump(kmeans, open("models/kmeans.pkl", "wb"))

    # Save cluster assignments
    pd.DataFrame(clusters, columns=['cluster']).to_csv("data/cluster_labels.csv", index=False)

    print(f"KMeans trained with {k} clusters and saved successfully!")
    return clusters


def load_models():
    """
    Load all necessary models for recommendation.
    """
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
    ohe = pickle.load(open("models/city_encoder.pkl", "rb"))
    mlb = pickle.load(open("models/cuisine_encoder.pkl", "rb"))
    kmeans = pickle.load(open("models/kmeans.pkl", "rb"))
    return scaler, ohe, mlb, kmeans


def encode_input(city, rating, rating_count, cost, cuisine_list):
    """
    Encode user input into the same vector format as encoded_data.csv
    """
    scaler, ohe, mlb, _ = load_models()

    # numeric
    num = scaler.transform([[rating, rating_count, cost]])

    # city
    city_encoded = ohe.transform([[city]])

    # cuisine
    cuisine_encoded = mlb.transform([cuisine_list])

    # final vector
    final_vec = np.hstack([num, city_encoded, cuisine_encoded])

    return final_vec


from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

def recommend_restaurants(user_vector, user_city, top_n=10):
    # Load models
    scaler, ohe, mlb, kmeans = load_models()

    # Load data (encoded and cleaned)
    encoded = pd.read_csv("data/encoded_data.csv").values
    cleaned = pd.read_csv("data/cleaned_data.csv")

    # Predict cluster
    user_cluster = kmeans.predict(user_vector)[0]

    # Handle tiny cluster (rare outlier cluster)
    tiny_clusters = [7]
    if user_cluster in tiny_clusters:
        distances = kmeans.transform(user_vector)[0]
        for cid in np.argsort(distances):
            if cid not in tiny_clusters:
                user_cluster = cid
                break

    # Get labels
    labels = pd.read_csv("data/cluster_labels.csv", header=None)
    labels.columns = ["cluster"]

    # Candidate generation
    cluster_indices = np.where(labels["cluster"] == user_cluster)[0]
    candidates_clean = cleaned.iloc[cluster_indices]
    candidates_encoded = encoded[cluster_indices]

    # Model constraint: city filter
    city_mask = candidates_clean["city"] == user_city
    candidates_clean = candidates_clean[city_mask]
    candidates_encoded = candidates_encoded[city_mask.values]

    # If no candidates remain, fallback to all restaurants in this city
    if len(candidates_clean) == 0:
        candidates_clean = cleaned[cleaned["city"] == user_city]
        # Re-encode entire city dataset
        candidates_encoded = encoded[cleaned["city"] == user_city]

    # Compute cosine similarity
    sims = cosine_similarity(user_vector, candidates_encoded)[0]

    # Sort by similarity (descending)
    sorted_idx = sims.argsort()[::-1]

    # Top-N
    results = candidates_clean.iloc[sorted_idx][:top_n].copy()
    results["similarity"] = sims[sorted_idx][:top_n]

    return results


