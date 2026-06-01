import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Necessary NLTK downloads
nltk.download('punkt')
nltk.download('stopwords')

def clean_text(text):
    """
    Apply common text preprocessing steps:
    - Convert to lowercase
    - Remove punctuation
    - Tokenization
    - Remove stopwords
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Convert to lowercase
    text = text.lower()
    
    # 2. Remove punctuation
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    
    # 3. Tokenization
    tokens = word_tokenize(text)
    
    # 4. Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    
    # Joining back for TF-IDF 
    return " ".join(filtered_tokens)

if __name__ == "__main__":
    test_text = "I'm feeling very HAPPY and PROUD today! Let's work on the new project."
    print("Original:", test_text)
    print("Cleaned :", clean_text(test_text))
