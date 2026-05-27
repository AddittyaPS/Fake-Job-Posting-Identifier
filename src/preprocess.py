import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find('corpora/stopwords')
except:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]

    return ' '.join(words)


def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)

    text_columns = [
        'title', 'location', 'department',
        'company_profile', 'description',
        'requirements', 'benefits'
    ]

    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna('')

    df['combined_text'] = (
        df['title'] + ' ' +
        df['department'] + ' ' +
        df['company_profile'] + ' ' +
        df['description'] + ' ' +
        df['requirements'] + ' ' +
        df['benefits']
    )

    df['cleaned_text'] = df['combined_text'].apply(clean_text)

    return df