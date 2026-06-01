import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

class EmotionClassifier:
    def __init__(self, model_path='models/goemotions_model.pkl', vectorizer_path='models/tfidf_vectorizer_go.pkl'):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None

    def train(self, df):
        """
        Main logic for training, evaluation and saving.
        df should be preprocessed with 'cleaned_text' and 'emotion' columns.
        """
        X = df['cleaned_text']
        y = df['emotion']
        
        # 6. Split the dataset (Training/Testing)
        # Using a subset for faster training if the dataset is 50k+ but for a DS project, 
        # we try to use it all. Linear models are fast.
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 4. Feature Engineering: TF-IDF
        print("Transforming text to numbers using TF-IDF...")
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # 5. Train Model: Logistic Regression
        print("Training Logistic Regression model...")
        self.model = LogisticRegression(max_iter=1000, multi_class='ovr')
        self.model.fit(X_train_vec, y_train)
        
        # 7. Evaluate the model
        print("\n--- Model Evaluation ---")
        y_pred = self.model.predict(X_test_vec)
        
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy Score: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # 8. Save the trained model and vectorizer
        print("\nSaving model and vectorizer...")
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)
        
        return acc

    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            return True
        return False

    def predict(self, text):
        if not self.model:
            self.load_model()
        return self.model.predict(self.vectorizer.transform([text]))[0]

if __name__ == "__main__":
    # Test placeholders
    pass
