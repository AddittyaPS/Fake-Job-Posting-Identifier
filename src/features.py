import re
import requests
from urllib.parse import urlparse
import pandas as pd

def get_email_domain(email):
    if pd.isna(email) or '@' not in email:
        return "unknown"
    return email.split('@')[-1].lower()

def is_personal_email(email):
    personal_domains = [
        'gmail.com', 'yahoo.com', 'outlook.com',
        'hotmail.com', 'icloud.com'
    ]
    domain = get_email_domain(email)
    return 1 if domain in personal_domains else 0


def check_website_exists(url):
    import requests
    if not url:
        return 0
    if not url.startswith("http"):
        url = "https://" + url
    try:
        response = requests.get(url, timeout=3)
        return 1 if response.status_code < 400 else 0
    except:
        return 0


def get_domain_from_url(url):
    try:
        parsed = urlparse(url)
        return parsed.netloc.replace("www.", "")
    except:
        return "unknown"


def email_matches_company(email, website):
    if not email or not website:
        return 0

    email_domain = email.split('@')[-1].lower()
    website_domain = website.replace("https://", "").replace("http://", "").replace("www.", "").lower()

    return 1 if email_domain in website_domain else 0

def detect_urgency(text):
    urgent_words = [
        'urgent', 'immediate', 'asap', 'quick hiring',
        'apply now', 'limited time'
    ]
    text = str(text).lower()
    return 1 if any(word in text for word in urgent_words) else 0



def suspicious_score(text):
    keywords = [
    'earn money fast',
    'no experience required',
    'work from home',
    'easy income',
    'quick money',
    'high income quickly',
    'apply now',
    'limited seats',
    'instant payment',
    'no interview'
]
    text = str(text).lower()
    return sum(word in text for word in keywords)

def text_length(text):
    return len(str(text).split())

def high_salary_flag(salary, threshold=100000):
    try:
        return 1 if float(salary) > threshold else 0
    except:
        return 0