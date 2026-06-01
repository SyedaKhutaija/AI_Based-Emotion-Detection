import pandas as pd
import numpy as np
import os
import sys

# Root path fix
sys.path.append(os.getcwd())

from src.data_cleaning import preprocess_goemotions
from src.eda_module import generate_eda_charts
from src.model_training import EmotionClassifier

def main():
    print("--- Emotion and Behaviour Analytics: Pipeline Start ---")
    
    # 1. Load a large emotion dataset (CSV format)
    DATA_PATH = 'dataset/goemotions.csv'
    if not os.path.exists(DATA_PATH):
        print("Error: dataset/goemotions.csv not found! Download it first.")
        return

    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    # Scaling down to 20,000 samples for faster student project demonstration while still being 'large'
    if len(df) > 10000:
        print("Sampling 10,000 rows for development...")
        df = df.sample(10000, random_state=42)
    
    # 2. Perform data cleaning
    print("Step 2: Performing data cleaning and multi-class mapping...")
    clean_df = preprocess_goemotions(df)
    
    # 3. Perform Exploratory Data Analysis (EDA)
    print("Step 3: Generating EDA charts and word cloud...")
    generate_eda_charts(clean_df)
    
    # 4-8. Train, Feature Engineering (TF-IDF), Evaluation, Save
    print("Step 4-8: Training and Evaluating Model...")
    trainer = EmotionClassifier()
    accuracy = trainer.train(clean_df)
    
    print("\n--- Pipeline Success ---")
    print(f"Final Model Accuracy: {accuracy:.4f}")
    print("All models and analytics charts are saved.")

if __name__ == "__main__":
    main()
