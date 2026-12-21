# Article Summarization Tool

A Streamlit app that generates a short summary of a news article or blog post. It lets you compare **extractive** methods (which copy the most important sentences) with **abstractive** models (which write a new summary).

**Demo:** https://article-summarizer-demo.streamlit.app

## Models in the app

| Model | Type | Notes |
|---|---|---|
| Lead-3 | Extractive | First 3 sentences of the article |
| TextRank | Extractive | TF-IDF sentence graph + PageRank, tunable number of sentences |
| BART-base fine-tuned | Abstractive | Our model, fine-tuned on 10k CNN/DailyMail articles ([`sama-0waleed-02/bart-base-cnn-summarizer`](https://huggingface.co/sama-0waleed-02/bart-base-cnn-summarizer)) |
| DistilBART pretrained | Abstractive | [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6), used as a pretrained reference |
| Seq2Seq LSTM + Attention | Abstractive | Our own LSTM trained from scratch, included for comparison |

The app shows the summary, article and summary length, the compression ratio, and an explanation: highlighted sentences for the extractive models, and how much of the article the model could read for the abstractive ones.

## Results (test set, 1000 articles, ROUGE F1 x100)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-3 | 40.36 | 17.63 | 25.10 |
| TextRank (k=3) | 35.73 | 14.41 | 23.46 |
| Seq2Seq LSTM (baseline) | 12.51 | 1.31 | 10.37 |
| Seq2Seq LSTM + Attention | 16.73 | 1.98 | 12.48 |
| BART-base fine-tuned (10k) | 41.27 | 18.74 | 27.90 |
| DistilBART pretrained (reference) | 44.61 | 21.50 | 30.57 |

The Seq2Seq LSTM is also available in the app for comparison. Its summaries are much weaker than the pretrained models.

## Dataset

[CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) (news articles with human-written highlights). We used a random sample of 10,000 training, 1,000 validation and 1,000 test articles (seed 42).

## Run locally

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
streamlit run app.py
```

The first time you pick a BART model, it is downloaded from Hugging Face and cached, which needs an internet connection and some time.

## Project structure

```
app.py                 Streamlit interface
model/predict.py       loads the models and implements inference(...)
model/preprocess.py    text cleaning
model/textrank.py      TextRank and sentence selection
requirements.txt
CONTRIBUTIONS.md
```

## Notes and limitations

- BART models read at most 512 tokens (DistilBART 1024), so the end of very long articles is not used.
- Abstractive models can repeat phrases or state details that are not in the article.
- ROUGE measures word overlap and cannot judge coherence or factual accuracy.

## Team

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
