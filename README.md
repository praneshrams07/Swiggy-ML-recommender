# Swiggy Restaurant Recommendation System  
A Machine Learning–powered restaurant recommender built using **Streamlit**, **Scikit-Learn**, and **Cosine Similarity**.

---

## 📌 Project Overview

This project builds an intelligent restaurant recommendation engine similar to **Swiggy/Zomato**, based on:

- **Data cleaning and preprocessing**
- **One-Hot & Multi-Label Encoding**
- **KMeans clustering** for candidate generation
- **Cosine similarity** for ML-based ranking
- **Streamlit UI** for interactive exploration

The system recommends restaurants based on:

- **City**
- **Minimum rating**
- **Rating count**
- **Cost for two**
- **Preferred cuisines**

---

## 📂 Project Structure

```
project/
│
├── data/
│ ├── raw_swiggy.csv
│ ├── cleaned_data.csv
│ ├── encoded_data.csv
│ ├── cluster_labels.csv
│
├── models/
│ ├── scaler.pkl
│ ├── city_encoder.pkl
│ ├── cuisine_encoder.pkl
│ ├── kmeans.pkl
│
├── src/
│ ├── preprocess.py
│ ├── encode.py
│ ├── recommend.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## ⚙️ How It Works

### **1. Data Preprocessing (`src/preprocess.py`)**
- Removes missing or corrupted values  
- Cleans numerical fields: cost, rating, rating_count  
- Extracts and normalizes city information  
- Splits cuisine strings into lists  
- Removes extreme outliers  
- Saves processed datasets:
  - `cleaned_data.csv`
  - `encoded_data.csv`

### **2. Encoding (`src/encode.py`)**
- **StandardScaler** → Normalizes numeric fields  
- **OneHotEncoder** → Encodes city  
- **MultiLabelBinarizer** → Encodes cuisines  
- Combines all features into a final **restaurant vector**

### **3. Clustering (Candidate Generation)**
- Trains **KMeans** to group restaurants into taste clusters  
- Saves `kmeans.pkl` and `cluster_labels.csv`  
- Helps reduce search space dramatically

### **4. Cosine Similarity Ranking (`src/recommend.py`)**
- Predicts the user’s cluster  
- Filters restaurants within the same city  
- Computes cosine similarity between:
  - **User preference vector**
  - **Restaurant vectors**
- Sorts restaurants by similarity score  
- Returns **Top-N** final recommendations  

### **5. Streamlit Application (`app.py`)**
- Collects user inputs  
- Encodes them into a vector  
- Calls the recommendation engine  
- Displays:
  - Restaurant name  
  - Rating  
  - City  
  - Cuisine list  
  - Cost  
  - Swiggy URL  

---

## 🛠 Installation & Setup

### **1. Clone the repository**
```
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```
### **2. Create a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate     # Mac & Linux
venv\Scripts\activate        # Windows
```
### **3. Install dependencies**
```bash
pip install -r requirements.txt
```
### **4. Run preprocessing & model training**
```bash
python main.py
```
### **5. Launch the Streamlit app**
```bash
streamlit run app.py
```

## **⭐ Features**

- ML-driven recommendations, not rule-based
- Hybrid model: Clustering + Cosine Similarity
- Handles multi-cuisine encoding
- Scalable to large datasets
- Modular design (easy to extend)

## **👤 Author**

Praneshram S