import os
import sys
import pandas as pd
import numpy as np
import cv2
from tensorflow.keras.utils import to_categorical
from src.image_processor import ImageEmotionAnalyzer

# Root path fix
sys.path.append(os.getcwd())

def train_image_vgg():
    print("--- Facial Emotion Model Training (Architecture Demo) ---")
    
    analyzer = ImageEmotionAnalyzer()
    
    # 1. Look for FER2013 Dataset
    dataset_path = 'dataset/fer2013.csv'
    if not os.path.exists(dataset_path):
        print(f"Warning: {dataset_path} not found.")
        print("Generating small synthetic dataset for architectural demonstration...")
        # Create dummy data if no real data
        X = np.random.rand(500, 48, 48, 1).astype('float32')
        y = to_categorical(np.random.randint(0, 7, 500), 7)
    else:
        print("Loading FER2013 dataset...")
        df = pd.read_csv(dataset_path)
        # Assuming FER2013 format: 'pixels' column (space separated) and 'emotion' column
        pixels = df['pixels'].tolist()
        width, height = 48, 48
        X = []
        for p in pixels:
            face = [int(pixel) for pixel in p.split(' ')]
            face = np.asarray(face).reshape(width, height)
            X.append(face.astype('float32') / 255.0)
        X = np.expand_dims(np.asarray(X), -1)
        y = to_categorical(df['emotion'], 7)

    # 2. Split (Simplified for demo)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 3. Create Architecture
    print("Building 13-layer CNN model...")
    model = analyzer.create_model_architecture()
    
    # 4. Train
    print("Starting training...")
    model.fit(X_train, y_train, epochs=3, batch_size=64, validation_data=(X_test, y_test))
    
    # 5. Save
    model_path = 'models/custom_image_model.h5'
    os.makedirs('models', exist_ok=True)
    model.save(model_path)
    print(f"Custom model saved to {model_path}")
    print("--- Training Complete ---")

if __name__ == "__main__":
    train_image_vgg()
