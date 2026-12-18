import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from model.preprocess import clean_text_light

ARTIFACTS_DIR = Path(
    os.environ.get("LSTM_ARTIFACTS_DIR", Path(__file__).parent / "lstm_artifacts")
)


@lru_cache(maxsize=1)
def _load():
    with open(ARTIFACTS_DIR / "lstm_config.json") as f:
        cfg = json.load(f)
    with open(ARTIFACTS_DIR / "x_tokenizer.pkl", "rb") as f:
        x_tok = pickle.load(f)
    with open(ARTIFACTS_DIR / "y_tokenizer.pkl", "rb") as f:
        y_tok = pickle.load(f)
    enc_model = load_model(ARTIFACTS_DIR / "encoder.keras", compile=False)
    dec_model = load_model(ARTIFACTS_DIR / "decoder.keras", compile=False)
    return cfg, x_tok, y_tok, enc_model, dec_model


def _prepare(text):
    return clean_text_light(text).lower()


def summarize_batch(texts, batch_size=64, max_len=None):
    cfg, x_tok, y_tok, enc_model, dec_model = _load()
    max_text_len = cfg["MAX_TEXT_LEN"]
    max_len = max_len or cfg["MAX_SUM_LEN"]
    start, unk = cfg["START"], cfg["UNK"]

    outs = []
    for i in range(0, len(texts), batch_size):
        batch = [_prepare(t) if isinstance(t, str) else "" for t in texts[i:i + batch_size]]
        seq = pad_sequences(
            x_tok.texts_to_sequences(batch),
            maxlen=max_text_len, padding="post", truncating="post",
        )
        enc_out, h, c = enc_model.predict(seq, verbose=0)

        n = len(batch)
        tok = np.full((n, 1), start)
        ids = [[] for _ in range(n)]
        done = np.zeros(n, dtype=bool)

        for _ in range(max_len):
            probs, h, c = dec_model.predict([tok, h, c, enc_out], verbose=0)
            p = probs[:, -1, :].copy()
            p[:, [0, unk]] = 0

            for j in range(n):
                if len(ids[j]) >= 2:
                    a, b = ids[j][-2], ids[j][-1]
                    for k in range(len(ids[j]) - 2):
                        if ids[j][k] == a and ids[j][k + 1] == b:
                            p[j, ids[j][k + 2]] = 0

            idx = p.argmax(1)
            for j, k in enumerate(idx):
                if done[j]:
                    continue
                w = y_tok.index_word.get(int(k))
                if w is None or w == "eostok":
                    done[j] = True
                else:
                    ids[j].append(int(k))
            if done.all():
                break
            tok = idx.reshape(-1, 1)

        outs += [" ".join(y_tok.index_word[t] for t in r) for r in ids]
    return outs


def summarize(raw_text, max_len=None):
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""
    return summarize_batch([raw_text], max_len=max_len)[0]
