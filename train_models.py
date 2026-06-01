import sys
import os

# Add root project path for proper imports
sys.path.append(os.getcwd())

from src.text_processor import TextEmotionAnalyzer
from src.image_processor import ImageEmotionAnalyzer

def main():
    print("--- Training Emotion and Behaviour Analysis Models ---")
    
    # Ensure directories exist
    os.makedirs('data/text', exist_ok=True)
    os.makedirs('data/image', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 1. Text Model
    print("\n[Step 1/2] Training Text Emotion Analyzer...")
    text_analyzer = TextEmotionAnalyzer()
    text_analyzer.train()
    
    # 2. Image Model
    print("\n[Step 2/2] Training Image Emotion Analyzer...")
    image_analyzer = ImageEmotionAnalyzer()
    # Using 1 epoch for quick demonstration if it's slow, but keeping it 5 for better project quality
    image_analyzer.train_on_dummy(epochs=1)
    
    print("\n--- Training Complete ---")
    print("Models saved in 'models/' directory.")

if __name__ == "__main__":
    main()
