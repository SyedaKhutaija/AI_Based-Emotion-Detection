import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
import os

# Download NLTK data
try:
    nltk.download('stopwords')
except:
    pass

def clean_text(text):
    """
    Step-by-step cleaning of text data:
    1. Convert to lowercase
    2. Remove punctuation
    3. Remove stopwords
    4. Remove multiple whitespaces
    """
    if pd.isna(text):
        return ""
    
    # 1. Lowercase
    text = str(text).lower()
    
    # 2. Remove punctuation and special characters
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Stopwords removal
    stop_words = set(stopwords.words('english'))
    text = " ".join([word for word in text.split() if word not in stop_words])
    
    # 4. Strip extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_goemotions(df):
    """
    Transform GoEmotions (multi-label) into a single-label dataset for the project.
    GoEmotions has 27 labels. We pick the most frequent ones for a cleaner DS project.
    """
    # Define columns to keep (common emotions)
    emotion_cols = [
        'admiration', 'amusement', 'anger', 'annoyance', 'approval', 
        'caring', 'confusion', 'curiosity', 'desire', 'disappointment', 
        'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear', 
        'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism', 
        'pride', 'realization', 'relief', 'remorse', 'sadness', 'surprise', 
        'neutral'
    ]
    
    # Filter columns that actually exist in the dataframe
    df_cols = df.columns.tolist()
    available_cols = [c for c in emotion_cols if c in df_cols]
    
    # Find the column with value 1
    def get_emotion(row):
        for col in available_cols:
            if row[col] == 1:
                return col
        return 'neutral'

    df['emotion'] = df.apply(get_emotion, axis=1)
    
    # Keep only text and final emotion
    clean_df = df[['text', 'emotion']].copy()
    
    # Step 2: Cleaning duplicates and missing values
    clean_df.dropna(subset=['text', 'emotion'], inplace=True)
    clean_df.drop_duplicates(inplace=True)
    
    # Apply text cleaning
    print("Performing text cleaning...")
    clean_df['cleaned_text'] = clean_df['text'].apply(clean_text)
    
    # Remove rows where cleaned text is empty
    clean_df = clean_df[clean_df['cleaned_text'] != ""]
    
    return clean_df

if __name__ == "__main__":
    # Test on a small sample
    test_df = pd.DataFrame({
        'text': ["I love this project!", "This is so frustrating.", None, "I love this project!"],
        'love': [1, 0, 0, 1],
        'anger': [0, 1, 0, 0]
    })
    processed = preprocess_goemotions(test_df)
    print(processed)
