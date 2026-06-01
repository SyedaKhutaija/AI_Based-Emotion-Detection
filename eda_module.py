import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
import numpy as np
import os
from collections import Counter

def generate_eda_charts(df, output_dir='eda_charts'):
    """
    Produce EDA visualizations for the project.
    df should have ['text', 'cleaned_text', 'emotion'] columns.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('fivethirtyeight')
    
    # 1. Emotion distribution visualization
    print("Generating Emotion Distribution chart...")
    plt.figure(figsize=(12, 6))
    sns.countplot(x='emotion', data=df, palette='magma')
    plt.xticks(rotation=45)
    plt.title("Emotion Frequency Distribution (GoEmotions)")
    plt.savefig(f"{output_dir}/emotion_dist.png", bbox_inches='tight')
    plt.close()
    
    # 2. Text length distribution
    print("Generating Text Length Distribution...")
    df['text_len'] = df['text'].astype(str).apply(len)
    plt.figure(figsize=(10, 5))
    sns.histplot(df['text_len'], bins=50, color='skyblue', kde=True)
    plt.title("Distribution of Text Lengths")
    plt.xlabel("Number of Characters")
    plt.savefig(f"{output_dir}/text_len_dist.png", bbox_inches='tight')
    plt.close()
    
    # 3. Word frequency analysis (Top 20 words)
    print("Performing Word Frequency Analysis...")
    all_words = " ".join(df['cleaned_text']).split()
    word_freq = Counter(all_words).most_common(20)
    words, counts = zip(*word_freq)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(counts), y=list(words), palette='viridis')
    plt.title("Top 20 Frequent Words in Dataset")
    plt.savefig(f"{output_dir}/word_frequency.png", bbox_inches='tight')
    plt.close()
    
    # 4. Word cloud visualization
    print("Creating Word Cloud...")
    wc = WordCloud(width=800, height=400, background_color='white', colormap='cool').generate(" ".join(all_words))
    plt.figure(figsize=(15, 8))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title("Popular Emotions Word Cloud")
    plt.savefig(f"{output_dir}/word_cloud.png", bbox_inches='tight')
    plt.close()
    
    print(f"EDA charts saved to {output_dir}")

if __name__ == "__main__":
    # Test on a small df
    pass
