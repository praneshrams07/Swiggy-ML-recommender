import pandas as pd
import numpy as np

valid_cuisines = {
    'North Indian', 'South Indian', 'Chinese', 'Indian', 'Fast Food', 'Biryani',
    'Desserts', 'Beverages', 'Bakery', 'Italian', 'Continental', 'Mexican',
    'American', 'Tibetan', 'Thai', 'Korean', 'Japanese', 'Arabian', 'Bengali',
    'Assamese', 'Punjabi', 'Seafood', 'Snacks', 'Healthy Food', 'Mughlai',
    'Tandoor', 'Grill', 'Andhra', 'Kerala', 'Goan', 'Rajasthani', 'Hyderabadi',
    'Gujarati', 'Street Food', 'Lebanese', 'Mediterranean', 'African',
    'Vietnamese', 'Waffle', 'Cafe', 'Pizza', 'Pastas', 'Salads', 'Kebabs',
    'Barbecue', 'Spanish', 'Oriya', 'Chettinad', 'Rayalaseema', 'Malwani',
    'Konkan', 'Coastal', 'Parsi', 'Sri Lankan', 'German', 'Portuguese',
    'Nepalese', 'Burmese', 'Indonesian', 'Singaporean', 'Sushi', 'Awadhi',
    'Turkish', 'European', 'Middle Eastern'
}

def clean_cuisine_list(cuisine_list):
    cleaned = []
    for c in cuisine_list:
        c = c.strip()
        if c in valid_cuisines:
            cleaned.append(c)
    return cleaned if cleaned else ['Unknown']


def preprocess_raw_data(path):
    df = pd.read_csv(path)

    # keep required columns
    df = df[['id', 'name', 'city', 'rating', 'rating_count', 'cost', 'cuisine', 'address', 'link', 'lic_no', 'menu']]

    # clean city
    df['city'] = df['city'].apply(lambda x: x.split(',')[-1].strip())

    # rating
    df['rating'] = df['rating'].replace('--', np.nan).astype(float)
    df['rating'] = df['rating'].fillna(df['rating'].median())

    # rating_count
    df['rating_count'] = df['rating_count'].replace('Too Few Ratings', '0')
    df['rating_count'] = df['rating_count'].str.replace(' ratings','',regex=False)
    df['rating_count'] = df['rating_count'].str.replace('K+','000',regex=False).str.replace('K','000',regex=False)
    df['rating_count'] = df['rating_count'].str.replace('+','',regex=False)
    df['rating_count'] = pd.to_numeric(df['rating_count'], errors='coerce').fillna(0)

    # cost
    df['cost'] = df['cost'].str.replace('₹','',regex=False)
    df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
    df['cost'] = df['cost'].fillna(df['cost'].median())
    df = df[df['cost'] <= 2000]

    # cuisine
    df['cuisine'] = df['cuisine'].fillna("Unknown")
    df['cuisine'] = df['cuisine'].apply(lambda x: x.split(","))
    df['cuisine'] = df['cuisine'].apply(clean_cuisine_list)

    df = df.reset_index(drop=True)
    return df
