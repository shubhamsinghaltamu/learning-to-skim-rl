"""Evaluate saved models on the IMDB test set without training.

Examples
  python3 -m skimrl.evaluate --run runs/ppo_cond_long_s0 --lam 0 0.25 1.0
  python3 -m skimrl.evaluate --run runs/full_s0 runs/prefix100_s0 runs/reinforce_lam0_N10_s0
  python3 -m skimrl.evaluate --run runs/ppo_lam0.25_s0 --n 2000      # quick check on 2,000 reviews
"""
import argparse
import time

import torch

from .agent import evaluate_full, evaluate_skim
from .data import load_imdb
from .saved import load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="one or more run directories")
    ap.add_argument("--lam", nargs="*", type=float, default=None,
                    help="reading costs for a conditioned agent (default: 0 0.25 1.0); fixed agents use their own")
    ap.add_argument("--n", type=int, default=None, help="evaluate on the first n test reviews only")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    D = load_imdb(args.data_dir)
    X, L, y = D["test"]
    if args.n:
        X, L, y = X[: args.n], L[: args.n], y[: args.n]
    print(f"{'run':<28}{'lambda':>8}{'accuracy':>10}{'read':>8}{'words':>8}{'sec':>6}")
    for run in args.run:
        reader, policy, cfg = load_run(run, len(D["itos"]))
        if cfg["kind"] == "supervised":
            t = time.time()
            c, f = evaluate_full(reader, X, L, y, prefix=cfg["prefix"])
            rows = [("-", c, f, time.time() - t)]
        else:
            lams = (args.lam if args.lam else [0.0, 0.25, 1.0]) if cfg["cond"] else [float(cfg["lam"])]
            rows = []
            for lam in lams:
                t = time.time()
                c, f = evaluate_skim(reader, policy, X, L, y, lam, cfg["R"], cfg["max_jumps"])
                rows.append((lam, c, f, time.time() - t))
        for lam, c, f, dt in rows:
            words = (f * L.float()).mean().item()
            print(f"{cfg['name'] + run[-3:]:<28}{str(lam):>8}{c.mean().item() * 100:>9.2f}%"
                  f"{f.mean().item() * 100:>7.1f}%{words:>8.1f}{dt:>6.1f}")


if __name__ == "__main__":
    main()
