"""Supervised training of the LSTM reader.

--prefix None : full-reading LSTM (accuracy reference, and the initial reader for every RL agent)
--prefix N    : baseline LSTM that only ever reads the first N words of each review
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from .agent import Reader, evaluate_full
from .data import load_imdb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--init", default=None, help="start from this reader checkpoint (used for prefix baselines)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    D = load_imdb(args.data_dir)
    Xtr, Ltr, ytr = D["train"]
    Xva, Lva, yva = D["val"]
    Xte, Lte, yte = D["test"]
    if args.prefix is not None:
        Ltr_used = torch.clamp(Ltr, max=args.prefix)
    else:
        Ltr_used = Ltr

    name = "full" if args.prefix is None else f"prefix{args.prefix}"
    run_dir = os.path.join(args.out, f"{name}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    model = Reader(len(D["itos"]))
    if args.init:
        model.load_state_dict(torch.load(args.init))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(args.seed)
    best, log = -1.0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            lb = Ltr_used[b]
            T = int(lb.max())
            logits = model(Xtr[b, :T], lb)
            loss = F.cross_entropy(logits, ytr[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        va_c, _ = evaluate_full(model, Xva, Lva, yva, prefix=args.prefix)
        va = va_c.mean().item()
        log.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": va, "time": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if va > best:  # model selection on the validation split
            best = va
            torch.save(model.state_dict(), os.path.join(run_dir, "reader.pt"))

    model.load_state_dict(torch.load(os.path.join(run_dir, "reader.pt")))
    te_c, te_f = evaluate_full(model, Xte, Lte, yte, prefix=args.prefix)
    res = {"method": name, "seed": args.seed, "val_acc": best, "test_acc": te_c.mean().item(),
           "frac_read": te_f.mean().item(), "log": log}
    torch.save({"correct": te_c.bool(), "frac": te_f.half()}, os.path.join(run_dir, "test_outputs.pt"))
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}))


if __name__ == "__main__":
    main()
