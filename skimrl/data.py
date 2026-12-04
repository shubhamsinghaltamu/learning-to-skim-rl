"""IMDB data loading, tokenisation and caching.

Dataset: the IMDB Large Movie Review dataset (Maas et al., 2011), 25,000 train /
25,000 test reviews. We download a copy of the original split that is mirrored
as two .xlsx files in the public GitHub repository
laxmimerit/IMDB-Movie-Reviews-Large-Dataset-50k (the official Stanford host was
not reachable from our compute environment).
"""
import os
import re
import urllib.request
from collections import Counter

import numpy as np
import torch

URLS = {
    "train": "https://raw.githubusercontent.com/laxmimerit/IMDB-Movie-Reviews-Large-Dataset-50k/master/train.xlsx",
    "test": "https://raw.githubusercontent.com/laxmimerit/IMDB-Movie-Reviews-Large-Dataset-50k/master/test.xlsx",
}
PAD, UNK = 0, 1
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    text = str(text).lower().replace("<br />", " ").replace("<br/>", " ")
    return WORD_RE.findall(text)


def _read_split(data_dir, split):
    import pandas as pd

    path = os.path.join(data_dir, f"{split}.xlsx")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        print(f"downloading {URLS[split]}")
        urllib.request.urlretrieve(URLS[split], path)
    df = pd.read_excel(path)
    texts = df["Reviews"].tolist()
    labels = (df["Sentiment"].str.strip().str.lower() == "pos").astype(int).tolist()
    return texts, labels


def _encode(tok_lists, vocab, max_len):
    n = len(tok_lists)
    X = np.zeros((n, max_len), dtype=np.int64)
    L = np.zeros(n, dtype=np.int64)
    for i, toks in enumerate(tok_lists):
        ids = [vocab.get(t, UNK) for t in toks[:max_len]]
        if not ids:
            ids = [UNK]
        X[i, : len(ids)] = ids
        L[i] = len(ids)
    return torch.from_numpy(X), torch.from_numpy(L)


def load_imdb(data_dir="data", vocab_size=20000, max_len=400, val_size=2500, split_seed=1234):
    """Returns dict with train/val/test tensors (X, L, y), the vocab and raw test texts.

    The validation set is a fixed random subset of the official training split
    (same for every experiment seed). The vocabulary is built on the remaining
    training reviews only.
    """
    cache = os.path.join(data_dir, f"imdb_v{vocab_size}_L{max_len}_val{val_size}.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)

    tr_texts, tr_y = _read_split(data_dir, "train")
    te_texts, te_y = _read_split(data_dir, "test")
    tr_tok = [tokenize(t) for t in tr_texts]
    te_tok = [tokenize(t) for t in te_texts]

    rng = np.random.RandomState(split_seed)
    perm = rng.permutation(len(tr_tok))
    val_idx, trn_idx = perm[:val_size], perm[val_size:]

    counts = Counter()
    for i in trn_idx:
        counts.update(tr_tok[i])
    itos = ["<pad>", "<unk>"] + [w for w, _ in counts.most_common(vocab_size - 2)]
    vocab = {w: i for i, w in enumerate(itos)}

    out = {"itos": itos, "max_len": max_len}
    for name, idx in (("train", trn_idx), ("val", val_idx)):
        X, L = _encode([tr_tok[i] for i in idx], vocab, max_len)
        out[name] = (X, L, torch.tensor([tr_y[i] for i in idx]))
    X, L = _encode(te_tok, vocab, max_len)
    out["test"] = (X, L, torch.tensor(te_y))
    out["test_full_lengths"] = torch.tensor([len(t) for t in te_tok])
    torch.save(out, cache)
    return out
