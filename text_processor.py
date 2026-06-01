import pandas as pd
import numpy as np
import re
import nltk
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class TextEmotionAnalyzer:
    def __init__(self, model_path='models/text_emotion_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None

    def preprocess_text(self, text):
        """Simple cleaning for text."""
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text

    def generate_dummy_data(self, n=500):
        print("Generating dummy text dataset...")
        emotions = ['happy', 'sad', 'anger', 'neutral', 'surprise']
        phrases = {
            'happy': ["great day", "loving this", "success", "joyful", "win"],
            'sad': ["feeling down", "disappointed", "so sad", "missed", "lonely"],
            'anger': ["furious", "annoying", "stop this", "bad", "unacceptable"],
            'neutral': ["it is fine", "okay", "calm", "standard", "average"],
            'surprise': ["amazing", "wow", "shocked", "unexpected", "incredible"]
        }
        
        data = []
        for _ in range(n):
            emotion = np.random.choice(emotions)
            phrase = np.random.choice(phrases[emotion])
            data.append({'text': phrase, 'emotion': emotion})
        
        df = pd.DataFrame(data)
        os.makedirs('data/text', exist_ok=True)
        df.to_csv('data/text/text_emotions.csv', index=False)
        return df

    def train(self, data_path='data/text/text_emotions.csv'):
        if not os.path.exists(data_path):
            df = self.generate_dummy_data()
        else:
            df = pd.read_csv(data_path)

        df['cleaned'] = df['text'].apply(self.preprocess_text)
        X = df['cleaned']
        y = df['emotion']
        
        self.vectorizer = TfidfVectorizer(max_features=1000)
        X_vec = self.vectorizer.fit_transform(X)
        
        self.model = LogisticRegression(max_iter=100)
        self.model.fit(X_vec, y)
        
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)
        print(f"Text model trained and saved.")

    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            return True
        return False

    def predict(self, text):
        if self.model is None or self.vectorizer is None:
            if not self.load_model():
                # For demo purposes
                return "happy"
        
        cleaned = self.preprocess_text(text)
        vec = self.vectorizer.transform([cleaned])
        return self.model.predict(vec)[0]

if __name__ == "__main__":
    analyzer = TextEmotionAnalyzer()
    analyzer.train()
    print("Pred:", analyzer.predict("I love this"))
