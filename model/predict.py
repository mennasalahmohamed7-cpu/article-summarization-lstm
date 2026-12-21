"""Inference for the article summarization app.

inference(text, model_name, max_len, n_sentences) -> dict with the summary and
extra information the UI uses as an explanation.
"""
import gc

from nltk.tokenize import sent_tokenize

from model.preprocess import clean_text_light
from model.textrank import textrank_summary

# ------------------------------------------------------------------ models
HF_MODELS = {
    # name shown in the app : Hugging Face repo
    "BART-base fine-tuned": "sama-0waleed-02/bart-base-cnn-summarizer",
    "DistilBART pretrained": "sshleifer/distilbart-cnn-12-6",
}
MAX_INPUT_TOKENS = {
    "BART-base fine-tuned": 512,      # length used when the model was trained and tested
    "DistilBART pretrained": 1024,    # the model's own limit
}
EXTRACTIVE = ["Lead-3", "TextRank"]
MODEL_NAMES = EXTRACTIVE + list(HF_MODELS) + ["Seq2Seq LSTM"]

MODEL_INFO = {
    "Lead-3": "Takes the first 3 sentences. Very fast, surprisingly strong on news.",
    "TextRank": "Picks the most important sentences with a graph algorithm. Copies sentences, never rewrites.",
    "BART-base fine-tuned": "Our own BART-base, fine-tuned on 10k CNN/DailyMail articles. Writes a new summary.",
    "DistilBART pretrained": "Ready-made DistilBART trained on all of CNN/DailyMail. Best scores, but a bigger download.",
}
MODEL_INFO["Seq2Seq LSTM"] = "Our own LSTM with attention, trained from scratch on 10k articles. Weak summaries, shown for comparison."

# Generation settings used when the models were evaluated
GEN_KWARGS = dict(num_beams=4, min_length=30, early_stopping=True)
MIN_WORDS = 30

_CACHE = {}   # holds one transformer at a time to save memory


# ------------------------------------------------------------------ helpers
def _load_hf(name):
    if name in _CACHE:
        return _CACHE[name]
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    _CACHE.clear()
    gc.collect()

    repo = HF_MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    _CACHE[name] = (tokenizer, model, device)
    return _CACHE[name]


def _summarize_hf(cleaned, name, max_len):
    import torch

    tokenizer, model, device = _load_hf(name)
    limit = MAX_INPUT_TOKENS[name]

    total_tokens = len(tokenizer(cleaned, truncation=False, verbose=False)["input_ids"])
    enc = tokenizer(cleaned, max_length=limit, truncation=True, return_tensors="pt").to(device)

    gen = dict(GEN_KWARGS)
    gen["max_length"] = max_len
    gen["min_length"] = min(GEN_KWARGS["min_length"], max_len - 5)

    with torch.inference_mode():
        ids = model.generate(**enc, **gen)

    summary = tokenizer.decode(ids[0], skip_special_tokens=True).strip()
    return summary, total_tokens, limit


def _result(name, cleaned, summary, **extra):
    article_words = len(cleaned.split())
    summary_words = len(summary.split())
    result = {
        "model": name,
        "summary": summary,
        "article_words": article_words,
        "summary_words": summary_words,
        "compression": summary_words / article_words if article_words else 0.0,
        "sentences": None,
        "selected": None,
        "input_tokens": None,
        "token_limit": None,
        "truncated": None,
    }
    result.update(extra)
    return result


# ------------------------------------------------------------------ main entry point
def inference(text, model_name="BART-base fine-tuned", max_len=128, n_sentences=3):
    if not text or not text.strip():
        raise ValueError("Please paste an article first.")
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")

    cleaned = clean_text_light(text)
    if len(cleaned.split()) < MIN_WORDS:
        raise ValueError(f"The text is too short to summarize. Paste at least {MIN_WORDS} words.")

    if model_name == "Lead-3":
        sentences = sent_tokenize(cleaned)
        selected = list(range(min(3, len(sentences))))
        summary = " ".join(sentences[i] for i in selected)
        return _result(model_name, cleaned, summary, sentences=sentences, selected=selected)

    if model_name == "TextRank":
        summary, sentences, selected = textrank_summary(cleaned, k=n_sentences, return_indices=True)
        return _result(model_name, cleaned, summary, sentences=sentences, selected=selected)

    if model_name == "Seq2Seq LSTM":
        from predict_lstm import summarize
        summary = summarize(cleaned)
        return _result(model_name, cleaned, summary, lstm=True)
    
    summary, total_tokens, limit = _summarize_hf(cleaned, model_name, max_len)
    return _result(model_name, cleaned, summary,
                   input_tokens=total_tokens, token_limit=limit, truncated=total_tokens > limit)
