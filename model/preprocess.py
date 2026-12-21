import re


def clean_text_light(text):
    """Light cleaning used by every model: removes news boilerplate, URLs, HTML and extra spaces.
    Keeps case and punctuation (BART needs them)."""
    text = str(text)
    text = re.sub(r'^.{0,120}?\(CNN\)\s*(?:--|-|\u2014)?\s*', '', text, count=1)
    text = re.sub(r'^By \. [^.]{0,60}? \. ', '', text, count=1)
    text = re.sub(r'PUBLISHED:\s*\.\s*.*?UPDATED:\s*\.\s*.*?\d{4}\s*\.\s*', '', text, count=1)
    text = re.sub(r'^Last updated at .*?\d{4}\s*\.\s*', '', text, count=1)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
