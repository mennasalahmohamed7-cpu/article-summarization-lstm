import numpy as np
from rouge_score import rouge_scorer

_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

def compute_rouge(predictions, references):
    scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    for pred, ref in zip(predictions, references):
        s = _scorer.score(ref, pred)
        for k in scores:
            scores[k].append(s[k].fmeasure)
    return {k: round(float(np.mean(v)) * 100, 2) for k, v in scores.items()}
