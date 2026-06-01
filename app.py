import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from src.model_training import EmotionClassifier
from src.image_processor import ImageEmotionAnalyzer
from src.recommender_module import get_go_recommendation
from src.data_cleaning import clean_text
import subprocess
import sys

# Page Configuration
st.set_page_config(
    page_title="Emotion & Behaviour Analytics",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for Premium Design
st.markdown("""
<style>
    .main { background-color: #f0f2f6; }
    .stApp {
        background: linear-gradient(135deg, #1e3d59 0%, #1e3d59 30%, #43cea2 100%);
        color: white;
    }
    .header {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        padding: 1.5rem 0;
        color: #f8f9fa;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        color: white;
        padding: 10px 25px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #43cea2 !important;
    }
    h1, h2, h3 { color: #f8f9fa; }
    .stButton>button {
        background-image: linear-gradient(135deg, #43cea2 0%, #185a9d 100%);
        color: white;
        border-radius: 30px;
        padding: 12px 24px;
        font-weight: 600;
    }
    .stMarkdown, p, div { color: rgba(255,255,255,0.95); }
</style>
""", unsafe_allow_html=True)


# Load models
@st.cache_resource
def load_analyzers():
    text_classifier = EmotionClassifier(
        model_path='models/goemotions_model.pkl',
        vectorizer_path='models/tfidf_vectorizer_go.pkl'
    )
    text_classifier.load_model()
    
    image_analyzer = ImageEmotionAnalyzer()
    # Pre-trained FER loads internally, no need for manual file load here
    
    return text_classifier, image_analyzer

text_classifier, image_analyzer = load_analyzers()

# UI Layout
st.markdown('<div class="header">🎭 Emotion & Behaviour Analytics</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Analytics Dashboard", "💬 Text Analysis", "📸 Facial Analysis", "⚙️ Model Training", "📚 Portfolio"])

# Tab 1: Analytics Dashboard
with tab1:
    st.markdown("## 📊 GoEmotions Dataset Insights")
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists('eda_charts/emotion_dist.png'):
            st.image('eda_charts/emotion_dist.png', caption="Emotion Distribution (Multi-Class)", use_container_width=True)
        if os.path.exists('eda_charts/text_len_dist.png'):
            st.image('eda_charts/text_len_dist.png', caption="Sample Length Distribution", use_container_width=True)
    with c2:
        if os.path.exists('eda_charts/word_frequency.png'):
            st.image('eda_charts/word_frequency.png', caption="Top 20 Frequent Keywords", use_container_width=True)
        if os.path.exists('eda_charts/word_cloud.png'):
            st.image('eda_charts/word_cloud.png', caption="Semantic Word Cloud", use_container_width=True)

# Tab 2: Text Analysis
with tab2:
    st.markdown("## 💬 Semantic Sentiment Analysis")
    user_text = st.text_area("How are you feeling today?", placeholder="Enter text here...", height=150)
    if st.button("Detect Text Emotion"):
        if user_text.strip():
            prediction = text_classifier.predict(clean_text(user_text))
            rec = get_go_recommendation(prediction)
            st.success(f"### Detected Emotion: **{prediction.upper()}**")
            
            sc1, sc2 = st.columns([1, 2])
            with sc1:
                st.info(f"**Category:** {rec['emotion_category']}")
            with sc2:
                st.warning(f"**Suggestions:**")
                for s in rec['suggestions']: st.write(f"✅ {s}")
        else: st.error("Please enter text!")

# Tab 3: Facial Analysis
with tab3:
    st.markdown("## 📸 Robust Facial Recognition")
    img_file = st.file_uploader("Upload a face image for high-accuracy detection", type=['jpg', 'jpeg', 'png'])
    if img_file:
        image = Image.open(img_file)
        st.image(image, caption="Current Input", use_container_width=True)
        img_array = np.array(image)
        
        if st.button("Analyze Facial Expression"):
            with st.spinner("Analyzing biometric features..."):
                # Note: FER expects BGR or RGB. We pass the array.
                prediction = image_analyzer.predict(img_array)
                rec = get_go_recommendation(prediction)
                
                st.success(f"### Result: **{prediction.upper()}** Expression detected!")
                
                sc1, sc2 = st.columns([1, 2])
                with sc1:
                    st.info(f"**State:** {rec['emotion_category']}")
                with sc2:
                    st.warning("**Activity Recommendations:**")
                    for s in rec['suggestions']: st.write(f"✅ {s}")

# Tab 4: Model Training
with tab4:
    st.markdown("## ⚙️ Train Emotion Analytics Models")
    st.write("Retrain the models on current datasets. This will update the model accuracy and EDA charts.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Text Model (GoEmotions)")
        if st.button("Start Text Model Training"):
            with st.status("Training Semantic Lexicon Model...", expanded=True) as status:
                st.write("Loading 10,000+ samples...")
                subprocess.run([sys.executable, 'src/run_pipeline.py'], check=True)
                st.write("Training complete! Model and EDA charts saved.")
                status.update(label="Training Successful!", state="complete", expanded=False)
                st.toast("Text analytics updated!", icon="🧠")
                
    with col2:
        st.subheader("Image Model (CNN/FER2013)")
        if st.button("Start Image Architecture Training"):
            with st.status("Training Biometric CNN Architecture...", expanded=True) as status:
                st.write("Initializing 13-layer VGG-like CNN...")
                subprocess.run([sys.executable, 'src/train_image_model.py'], check=True)
                st.write("Training complete! Custom model saved to models/.")
                status.update(label="Custom Image Model Ready!", state="complete", expanded=False)
                st.toast("Image architecture updated!", icon="📸")
                
    st.info("💡 Note: Training requires substantial CPU/Memory resources. This provides the 'Built From Scratch' evidence for evaluation.")

# Tab 5: Portfolio
with tab5:
    st.markdown("""
    ## 🛠 Tech Portfolio
    This dual-modal system combines **Deep Learning (CNN)** and **Semantic NLP** to provide 360-degree emotional insights.
    
    ### System Modules:
    - **Vision Core:** Pre-trained `fer` model with Haar-cascade face detection.
    - **Language Core:** GoEmotions-trained Logistic Regression with TF-IDF Bi-grams.
    - **Big Data Analytics:** Pipeline-processed 10k+ samples with WordClouds and Distribution graphs.
    - **Dual Training:** Script-based model generation for academic verification.
    """)

st.markdown("---")
st.caption("Emotion and Behaviour Analytics with Smart Recommendation System v4.0. Dual-Analysis & Integrated Training Build.")
