"""Show which words a saved skimming agent reads, and its prediction. No training needed.

Examples
  python3 -m skimrl.demo --text "This movie was a complete waste of time. The acting was wooden ..."
  python3 -m skimrl.demo --test_index 3 --lam 0 1.0            # a review from the IMDB test set
  python3 -m skimrl.demo --run runs/reinforce_lam0_N10_s0 --test_index 3   # LSTM-Jump reproduction

Words the agent read are printed normally; skipped words are replaced by '·'.
Custom text needs only data/vocab.json (included); --test_index downloads IMDB on first use.
"""
import argparse
import json
import os

import torch

from .agent import run_episodes
from .data import PAD, UNK, tokenize
from .saved import load_run

LABELS = ["negative", "positive"]


def encode(words, vocab, max_len=400):
    ids = [vocab.get(w, UNK) for w in words[:max_len]] or [UNK]
    return torch.tensor([ids]), torch.tensor([len(ids)])


def show(words, spans, width=100):
    read = [False] * len(words)
    for a, b in spans:
        for i in range(a, min(b, len(words))):
            read[i] = True
    out, line = [], ""
    for w, r in zip(words, read):
        tok = w if r else "·"
        if len(line) + len(tok) + 1 > width:
            out.append(line)
            line = ""
        line += tok + " "
    out.append(line)
    return "\n".join("    " + l for l in out), sum(read)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo_cond_long_s0", help="saved RL run directory")
    ap.add_argument("--text", default=None, help="a review to read")
    ap.add_argument("--test_index", type=int, default=None, help="index of an IMDB test review")
    ap.add_argument("--lam", nargs="*", type=float, default=[0.0, 1.0], help="reading cost(s) for a conditioned agent")
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()

    itos = json.load(open(os.path.join(args.data_dir, "vocab.json")))
    vocab = {w: i for i, w in enumerate(itos)}
    reader, policy, cfg = load_run(args.run, len(itos))
    if policy is None:
        raise SystemExit("--run must be an RL run (it needs a jump policy), e.g. runs/ppo_cond_long_s0")

    gold = None
    if args.text:
        words = tokenize(args.text)[:400]
    else:
        from .data import load_imdb
        D = load_imdb(args.data_dir)
        idx = args.test_index or 0
        X, L, y = D["test"]
        words = [itos[i] for i in X[idx, : L[idx]].tolist()]
        gold = LABELS[int(y[idx])]
    x, L = encode(words, vocab)

    lams = args.lam if cfg["cond"] else [float(cfg["lam"])]
    print(f"model: {args.run}   review length: {len(words)} words" + (f"   true label: {gold}" if gold else ""))
    for lam in lams:
        with torch.no_grad():
            logits, nread, _, spans = run_episodes(reader, policy, x, L, torch.tensor([lam]), cfg["R"],
                                                   cfg["max_jumps"], greedy=True, need_grad=False)
        p = torch.softmax(logits, -1)[0]
        text, n = show(words, spans[0])
        k = int(p.argmax())
        print(f"\nλ = {lam}: read {n}/{len(words)} words ({100 * n / len(words):.0f}%) -> "
              f"{LABELS[k]} (p = {p[k]:.2f})")
        print(text)


if __name__ == "__main__":
    main()
