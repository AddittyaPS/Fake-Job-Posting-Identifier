import sys
import os
sys.path.append(os.path.abspath("src"))

import streamlit as st
import joblib
import numpy as np

from preprocess import clean_text
from features import (
    is_personal_email,
    detect_urgency,
    suspicious_score,
    text_length,
    check_website_exists,
    email_matches_company
)

@st.cache_resource
def load_models():
    model = joblib.load("models/best_model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    pca = joblib.load("models/pca.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, vectorizer, pca, scaler

model, vectorizer, pca, scaler = load_models()

st.set_page_config(page_title="Fake Job Detector", layout="wide")

st.title("Advanced Fake Job Detection System")

email = st.text_input("Contact Email")
website = st.text_input("Company Website (optional)")
description = st.text_area("Job Description", height=200)

if st.button("Analyze Job"):

    if not description:
        st.warning("Please enter job description")
    else:
        cleaned = clean_text(description)

        X_text = vectorizer.transform([cleaned])

        personal = is_personal_email(email)
        urgency = detect_urgency(description)
        suspicious = suspicious_score(cleaned) * 2
        length = text_length(cleaned)

        structured = np.array([[personal, urgency, suspicious, length]])

        from scipy.sparse import hstack
        X = hstack([X_text, structured])

        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled.toarray())

        prediction = model.predict(X_pca)[0]

        try:
            prob = model.predict_proba(X_pca)[0]
        except:
            prob = [None, None]

        website_valid = check_website_exists(website) if website else 0
        email_match = email_matches_company(email, website) if website else 0

        risk_score = (
            suspicious +
            personal * 2 +
            (not website_valid) * 2 +
            (not email_match) * 1
        )

        if risk_score >= 6:
            final_prediction = 1
        elif risk_score >= 3:
            final_prediction = prediction
        else:
            final_prediction = prediction

        st.markdown("---")
        st.subheader("Result")

        if final_prediction == 1:
            st.error("FAKE JOB DETECTED")
            if prob[1] is not None:
                st.write(f"Model Confidence (Fake): {prob[1]*100:.2f}%")
        else:
            st.success("LEGITIMATE JOB")
            if prob[0] is not None:
                st.write(f"Model Confidence (Real): {prob[0]*100:.2f}%")

        st.markdown("### Risk Analysis")
        st.write(f"Risk Score: {risk_score}")

        if risk_score >= 6:
            st.error("High Risk")
        elif risk_score >= 3:
            st.warning("Suspicious")
        else:
            st.success("Low Risk")

        st.markdown("### Feature Insights")

        st.write(f"Personal Email: {'Yes' if personal else 'No'}")
        st.write(f"Urgency Detected: {'Yes' if urgency else 'No'}")
        st.write(f"Suspicious Score: {suspicious}")
        st.write(f"Text Length: {length}")

        st.markdown("### Website Validation")

        st.write(f"Website Exists: {'Yes' if website_valid else 'No'}")

        if website:
            st.write(f"Email matches domain: {'Yes' if email_match else 'No'}")

        if website and (website_valid == 0 or email_match == 0):
            st.warning("Website/email mismatch detected")