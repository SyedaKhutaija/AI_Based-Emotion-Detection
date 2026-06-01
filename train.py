import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import clean_text

# Paths for the project
DATA_PATH = r'c:\Employee_detection\dataset\employee_emotions.csv'
MODEL_PATH = r'c:\Employee_detection\models\emotion_model.pkl'
VECTORIZER_PATH = r'c:\Employee_detection\models\tfidf_vectorizer.pkl'

def train_model():
    """
    Train and save an emotion classification model:
    - Load the dataset
    - Text preprocessing
    - TF-IDF Vectorization
    - Train-Test Split
    - Logistic Regression model training
    - Evaluation
    - Save model and vectorizer
    """
    # 1. Load the dataset
    print("Loading dataset from...", DATA_PATH)
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print("Dataset not found at", DATA_PATH)
        return

    # 2. Text preprocessing (Clean the text)
    print("Cleaning text data...")
    df['clean_text'] = df['text'].apply(clean_text)

    # 3. TF-IDF Vectorization
    print("Performing TF-IDF Vectorization...")
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['clean_text'])
    y = df['emotion']

    # 4. Train-Test Split (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train Model (Logistic Regression)
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000) # Ensure convergence
    model.fit(X_train, y_train)

    # 6. Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {accuracy:.4f}")
    
    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix (Print report)
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # 7. Save Model and Vectorizer
    print("Saving model and vectorizer to models/ directory...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)
    print("Model saved successfully!")

if __name__ == "__main__":
    train_model()
