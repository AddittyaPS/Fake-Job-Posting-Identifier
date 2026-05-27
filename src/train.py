import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from preprocess import load_and_preprocess_data
from features import (
    is_personal_email,
    email_matches_company,
    detect_urgency,
    suspicious_score,
    text_length
)


def train_models():
    data_path = 'data/fake_job_postings.csv'

    if not os.path.exists(data_path):
        raise FileNotFoundError("Dataset not found!")

    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(data_path)

    print("Creating additional features...")

    if 'email' in df.columns:
        df['personal_email'] = df['email'].apply(is_personal_email)
    else:
        df['personal_email'] = 0

    if 'company_profile' in df.columns:
        df['urgency_flag'] = df['description'].apply(detect_urgency)
    else:
        df['urgency_flag'] = 0

    df['suspicious_score'] = df['cleaned_text'].apply(suspicious_score)*2
    df['text_length'] = df['cleaned_text'].apply(text_length)


    print("Applying TF-IDF with n-grams...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_text = vectorizer.fit_transform(df['cleaned_text'])

    print("Combining structured + text features...")

    structured_features = df[
        ['personal_email', 'urgency_flag', 'suspicious_score', 'text_length']
    ].values

    from scipy.sparse import hstack
    X = hstack([X_text, structured_features])

    y = df['fraudulent']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print("Applying PCA...")
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=100)
    X_train_pca = pca.fit_transform(X_train_scaled.toarray())
    X_test_pca = pca.transform(X_test_scaled.toarray())

   
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000,class_weight='balanced'),
        "SVM": SVC(probability=True,class_weight='balanced'),
        "Naive Bayes": MultinomialNB()
    }

    results = {}

    print("\nTraining models...\n")

    for name, model in models.items():
        print(f"Training {name}...")

        if name == "Naive Bayes":
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train_pca, y_train)
            y_pred = model.predict(X_test_pca)

    from sklearn.metrics import f1_score
    f1 = f1_score(y_test, y_pred)
    results[name] = f1
    print(f"{name} F1 Score: {f1:.4f}")

      
    best_model_name = max(results, key=results.get)
    print(f"\nBest Model: {best_model_name}")

    best_model = models[best_model_name]

    os.makedirs('models', exist_ok=True)

    joblib.dump(best_model, f'models/best_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    joblib.dump(pca, 'models/pca.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')

    print("All models saved successfully!")


if __name__ == "__main__":
    train_models()