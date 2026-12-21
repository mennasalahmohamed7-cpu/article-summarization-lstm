"""Summarization with the fine-tuned BART-base model (Member 3)."""
import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "sama-0waleed-02/bart-base-cnn-summarizer"

_tokenizer = None
_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load():
    """Load the model once, on first use."""
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(_device).eval()


def summarize(text: str, max_len: int = 128) -> str:
    """Return a summary of `text`."""
    _load()
    inputs = _tokenizer(
        [text], return_tensors="pt", truncation=True, max_length=512
    ).to(_device)
    with torch.no_grad():
        ids = _model.generate(
            **inputs,
            max_length=max_len,
            min_length=30,
            num_beams=4,
            early_stopping=True,
        )
    summary = _tokenizer.decode(ids[0], skip_special_tokens=True)
    return re.sub(r"\s+([.,!?;:])", r"\1", summary)  # remove space before punctuation


if __name__ == "__main__":
    sample = (
        "The city council voted on Tuesday to approve a new budget that includes "
        "funding for road repairs, public parks and a new library. The vote was 7 to 2, "
        "and construction is expected to begin next spring."
    )
    print(summarize(sample))