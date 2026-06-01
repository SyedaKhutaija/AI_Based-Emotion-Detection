# Emotion and Behaviour Analysis with Smart Recommendation System

## Project Overview
This project is an advanced Data Science application that analyzes employee/user emotions through two modalities: **Facial Expressions** (Computer Vision) and **Textual Sentiment** (Natural Language Processing). The system is designed to provide holistic insights and personalized activity recommendations, promoting workplace mental health and productivity.

### Key Features:
- **Facial Emotion Detection**: Uses a 13-layer Convolutional Neural Network (CNN) to classify emotions from images.
- **Textual Emotion Analysis**: Uses TF-IDF Vectorization and Logistic Regression for deep semantic sentiment detection.
- **Smart Recommendation Engine**: Dynamically suggests tasks (high-impact, operational, or supportive) based on the detected emotional state.
- **Analytics Dashboard**: Real-time visualization of emotion distribution and word frequency using Matplotlib and Seaborn.
- **Premium UI**: Built with Streamlit, featuring a modern, dark-themed glassmorphism design.

---

##  Project Structure:
- `data/`: Contains datasets and sample data.
- `models/`: Trained model binaries (`.h5`, `.pkl`).
- `src/`: Core logic modules (Image/Text processors, Recommender, Training scripts).
- `app.py`: Main interactive dashboard application.
- `requirements.txt`: Python dependencies.

---

##  Getting Started:
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the Models**: (Already pre-trained for demonstration)
   ```bash
   python src/train_models.py
   ```
3. **Launch the Application**:
   ```bash
   streamlit run app.py
   ```

---

##  Tech Stack:
- **Languages**: Python
- **Libraries**: Pandas, Numpy, Scikit-Learn, TensorFlow, OpenCV, Streamlit, Matplotlib, Seaborn.
- **Models**: CNN (VGG-like architecture), Logistic Regression + TF-IDF.

<img width="1052" height="524" alt="image" src="https://github.com/user-attachments/assets/57dd112a-52d0-4e5e-a6e0-ae52b47e8675" />
<img width="980" height="323" alt="image" src="https://github.com/user-attachments/assets/9f1385aa-23a8-4011-aa73-f9982013bc49" />

