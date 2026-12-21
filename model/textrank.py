import re
import numpy as np
import networkx as nx
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from model.preprocess import clean_text_light

for _pkg in ('punkt_tab', 'stopwords', 'wordnet'):
    nltk.download(_pkg, quiet=True)

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))


def clean_sentence_for_textrank(sentence):
    s = re.sub(r'[^a-z\s]', ' ', sentence.lower())
    tokens = [_lemmatizer.lemmatize(w) for w in s.split()
              if w not in _stop_words and len(w) > 2]
    return ' '.join(tokens)


def textrank_summary(text, k=3, return_indices=False):
    """Return the top-k sentences (original order). With return_indices=True also
    returns (summary, sentences, selected_indices) so the app can highlight them."""
    sentences = sent_tokenize(clean_text_light(text))
    if len(sentences) <= k:
        idx = list(range(len(sentences)))
    else:
        cleaned = [clean_sentence_for_textrank(s) for s in sentences]
        try:
            tfidf = TfidfVectorizer().fit_transform(cleaned)
            sim = cosine_similarity(tfidf)
            np.fill_diagonal(sim, 0)
            scores = nx.pagerank(nx.from_numpy_array(sim), max_iter=200)
            idx = sorted(sorted(scores, key=scores.get, reverse=True)[:k])
        except (ValueError, nx.PowerIterationFailedConvergence):
            idx = list(range(k))
    summary = ' '.join(sentences[i] for i in idx)
    return (summary, sentences, idx) if return_indices else summary
