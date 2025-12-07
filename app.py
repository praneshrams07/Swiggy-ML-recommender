import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from src.recommend import recommend_restaurants

st.set_page_config(page_title="Swiggy Restaurant Recommender", layout="wide")

# -----------------------------
# Load saved models & datasets
# -----------------------------
@st.cache_resource
def load_models():
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
    ohe = pickle.load(open("models/city_encoder.pkl", "rb"))
    mlb = pickle.load(open("models/cuisine_encoder.pkl", "rb"))
    kmeans = pickle.load(open("models/kmeans.pkl", "rb"))
    return scaler, ohe, mlb, kmeans

@st.cache_data
def load_data():
    cleaned = pd.read_csv("data/cleaned_data.csv")
    clusters = pd.read_csv("data/cluster_labels.csv")
    encoded = pd.read_csv("data/encoded_data.csv")
    return cleaned, clusters, encoded

scaler, ohe, mlb, kmeans = load_models()
cleaned_df, cluster_labels, encoded_df = load_data()


# -----------------------------
# Encoding user input
# -----------------------------
def encode_user_input(city, rating, rating_count, cost, cuisine_list):
    num = scaler.transform([[rating, rating_count, cost]])
    city_vec = ohe.transform([[city]])
    cuisine_vec = mlb.transform([cuisine_list])
    final_vec = np.hstack([num, city_vec, cuisine_vec])
    return final_vec


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🍽️ Swiggy Restaurant Recommendation System")
st.markdown("Get smart restaurant suggestions based on your taste!")
st.divider()

# INPUT FIELDS
city_list = sorted(cleaned_df['city'].unique())
cuisine_list_all = mlb.classes_

col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("📍 Select City", city_list)
    rating = st.slider("⭐ Minimum Rating", 1.0, 5.0, 4.0, 0.1)
    cost = st.slider("💰 Approx Cost for Two", 50, 2000, 300)

with col2:
    rating_count = st.number_input("🧑‍🤝‍🧑 Minimum Rating Count", min_value=0, max_value=20000, value=100)
    cuisines_selected = st.multiselect(
        "🍲 Preferred Cuisines",
        options=cuisine_list_all,
        default=["North Indian"]
    )

st.divider()

# -----------------------------
# BUTTON → Recommendations
# -----------------------------
results = None

if st.button("🔍 Find Restaurants"):

    if len(cuisines_selected) == 0:
        st.warning("Please select at least one cuisine.")
        st.stop()

    user_vector = encode_user_input(city, rating, rating_count, cost, cuisines_selected)

    results = recommend_restaurants(user_vector, city, top_n=10)

# -----------------------------
# DISPLAY RESULTS
# -----------------------------
if results is not None:
    st.subheader("🍴 Recommended Restaurants For You")

    for idx, row in results.iterrows():
        st.markdown(f"""
            ### **{row['name']}**  
            ⭐ Rating: **{row['rating']}**  
            📍 City: **{row['city']}**  
            🍽️ Cuisine: **{', '.join(eval(row['cuisine'])) if isinstance(row['cuisine'], str) else row['cuisine']}**  
            💰 Cost: **₹{int(row['cost'])}**  
            🔗 [View on Swiggy]({row['link']})
            ---
        """)
