import pandas as pd
from src.preprocess import preprocess_raw_data
from src.encode import encode_and_save
from src.recommend import train_kmeans

RAW_DATA_PATH = "data/raw_swiggy.csv"

def main():

    print("📌 Step 1: Loading & preprocessing raw data...")
    df = preprocess_raw_data(RAW_DATA_PATH)
    print("✔ Data preprocessed successfully")

    print("📌 Step 2: Encoding and saving encoders + vectors...")
    encode_and_save(df)
    print("✔ Encoded data and PKL files saved")

    print("📌 Step 3: Training KMeans...")
    train_kmeans("data/encoded_data.csv", k=8)
    print("✔ KMeans trained and saved")

    print("🎉 ALL DONE! You can now run the Streamlit app.")

if __name__ == "__main__":
    main()
    pass

# Expose variables for debugging
try:
    public_cleaned_df = cleaned_df
    public_encoded_df = encoded_df
    public_cluster_labels = cluster_labels
except:
    pass
