# Project Walkthrough: Emotion and Behaviour Analytics with Smart Recommendation System

## 1. Project Objective
This application represents a comprehensive Data Science effort to analyze human behavior through **Large-Scale Natural Language Processing**. It uses the **GoEmotions dataset** (Google Research), which contains 50,000+ human-annotated samples across 27 emotional categories.

---

## 2. Advanced Data Science Workflow

### A. Data Engineering & Cleaning (`src/data_cleaning.py`)
- **Cleaning Modules**: Systematically removes punctuation, converts to lowercase, handles missing values, and suppresses stopwords using NLTK.
- **Label Transformation**: Maps multi-label attributes to dominant emotional states for multi-class classification.

### B. Exploratory Data Analysis (`src/eda_module.py`)
Four key visualizations produced for evaluation:
- **Emotion Distribution**: A countplot showing the prevalence of each emotion.
- **Text Length Analysis**: A histogram distribution of character count per user input.
- **Token Frequency**: A detailed bar chart of the top 20 keywords.
- **Word Clouds**: An impactful visualization created via the `wordcloud` library for semantic insight.

### C. Feature Engineering & Modeling (`src/model_training.py`)
- **Pipeline**: uses **TF-IDF Vectorization** (ngram_range 1-2) to capture semantic context.
- **Model**: A **Logistic Regression** classifier (One-Vs-Rest) trained on a 10,000+ sample subset for maximum reliability.
- **Evaluation**: Accuracy scores, Confusion Matrices, and full Classification Reports are generated globally.

### D. Recommendation Engine (`src/recommender_module.py`)
Maps the 27 GoEmotions classes into three behavioral buckets:
1. **Positive/Energetic**: Leads to creative and innovative tasks.
2. **Balanced/Analytical**: Leads to operational and testing tasks.
3. **Low Energy/Stressful**: Leads to simple, supportive, or reflexive tasks.

---

## 3. How to Execute

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
pip install wordcloud
```

### Step 2: Run the Full Data Science Pipeline
This script downloads, cleans, analyzes, and trains the system:
```bash
python src/run_pipeline.py
```

### Step 3: Launch the Dashboard
```bash
streamlit run app.py
```

---

## 4. Business Value
The project demonstrates how companies can monitor **Emotion Distribution trends** in customer/employee feedback and provide **real-time proactive activity suggestions** to manage stress and optimize high-energy performance windows.

---
**Developed for BCA Data Science Advanced Project Evaluation.**
