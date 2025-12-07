import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split

def encode_and_save(df):
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # Fit encoders on TRAIN only
    scaler = StandardScaler()
    scaler.fit(train_df[['rating','rating_count','cost']])

    ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
    ohe.fit(train_df[['city']])

    mlb = MultiLabelBinarizer()
    mlb.fit(train_df['cuisine'])

    # Save pkl files
    pickle.dump(scaler, open('models/scaler.pkl','wb'))
    pickle.dump(ohe, open('models/city_encoder.pkl','wb'))
    pickle.dump(mlb, open('models/cuisine_encoder.pkl','wb'))

    # Transform FULL dataset
    num = scaler.transform(df[['rating','rating_count','cost']])
    city = ohe.transform(df[['city']])
    cuisine = mlb.transform(df['cuisine'])

    # Combine all vectors
    final_vectors = np.hstack([num, city, cuisine])

    # Save encoded vectors
    pd.DataFrame(final_vectors).to_csv("data/encoded_data.csv", index=False)
    df.to_csv("data/cleaned_data.csv", index=False)
