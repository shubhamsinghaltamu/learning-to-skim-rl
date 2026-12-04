"""RL training of the skimming policy (REINFORCE with learned baseline, or PPO).

Examples
  LSTM-Jump reproduction : --algo reinforce --lam 0 --max_jumps 10
  fixed-lambda agent      : --algo ppo --lam 0.25
  lambda-conditioned agent: --algo ppo --lam cond         (lambda ~ U[0, 1] per episode)
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from .agent import JumpPolicy, Reader, evaluate_skim, run_episodes
from .data import load_imdb

EVAL_LAMS = [0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def pg_update(policy, opt, dec, ret, args, algo):
    """One policy/value update from a batch of decisions. ret[j] = episode return of decision j."""
    feat, act, logp_old = dec["feat"], dec["act"], dec["logp"]
    stats = {}
    if algo == "reinforce":
        dist = policy.dist(feat)
        v = policy.value(feat)
        adv = (ret - v).detach()
        loss_pi = -(dist.log_prob(act) * adv).mean() - args.ent * dist.entropy().mean()
        loss_v = F.mse_loss(v, ret)
        opt.zero_grad()
        (loss_pi + 0.5 * loss_v).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        stats = {"entropy": dist.entropy().mean().item(), "v_loss": loss_v.item()}
    else:  # PPO with clipped surrogate (Schulman et al., 2017)
        with torch.no_grad():
            adv_all = ret - policy.value(feat)
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        n = len(act)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(n)
            for mb in perm.chunk(args.ppo_minibatches):
                dist = policy.dist(feat[mb])
                ratio = torch.exp(dist.log_prob(act[mb]) - logp_old[mb])
                a = adv_all[mb]
                loss_pi = -torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a).mean()
                loss_pi = loss_pi - args.ent * dist.entropy().mean()
                loss_v = F.mse_loss(policy.value(feat[mb]), ret[mb])
                opt.zero_grad()
                (loss_pi + 0.5 * loss_v).backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
        stats = {"entropy": dist.entropy().mean().item(), "v_loss": loss_v.item(),
                 "clip_frac": ((ratio - 1).abs() > args.clip).float().mean().item()}
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["reinforce", "ppo"], default="ppo")
    ap.add_argument("--lam", default="cond", help="a number (fixed reading cost) or 'cond'")
    ap.add_argument("--lam_max", type=float, default=1.0)
    ap.add_argument("--max_jumps", type=int, default=None)
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--K", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--reader_lr", type=float, default=3e-4)
    ap.add_argument("--pi_lr", type=float, default=1e-3)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--ppo_minibatches", type=int, default=4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cond = args.lam == "cond"
    lam_fixed = None if cond else float(args.lam)
    name = args.name or (f"{args.algo}_cond" if cond else f"{args.algo}_lam{args.lam}")
    if args.max_jumps is not None and args.name is None:
        name += f"_N{args.max_jumps}"
    run_dir = os.path.join(args.out, f"{name}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    D = load_imdb(args.data_dir)
    Xtr, Ltr, ytr = D["train"]
    Xva, Lva, yva = D["val"]
    Xte, Lte, yte = D["test"]
    Xv, Lv, yv = Xva[:1000], Lva[:1000], yva[:1000]  # small fixed subset for learning curves

    reader = Reader(len(D["itos"]))
    reader.load_state_dict(torch.load(os.path.join(args.out, f"full_s{args.seed}", "reader.pt")))
    policy = JumpPolicy(reader.hid, args.K)
    opt_r = torch.optim.Adam(reader.parameters(), lr=args.reader_lr)
    opt_p = torch.optim.Adam(policy.parameters(), lr=args.pi_lr)

    curve_lams = [0.0, 0.25, 1.0] if cond else [lam_fixed]
    g = torch.Generator().manual_seed(args.seed)
    n_updates = int(args.epochs * len(Xtr) / args.batch)
    log, vlog = [], []
    t0 = time.time()
    perm = torch.randperm(len(Xtr), generator=g)
    ptr = 0
    for u in range(1, n_updates + 1):
        if ptr + args.batch > len(perm):
            perm, ptr = torch.randperm(len(Xtr), generator=g), 0
        b = perm[ptr:ptr + args.batch]
        ptr += args.batch
        lb = Ltr[b]
        xb = Xtr[b, : int(lb.max())]
        lam = torch.rand(len(b), generator=g) * args.lam_max if cond else torch.full((len(b),), lam_fixed)

        reader.train()
        logits, nread, dec, _ = run_episodes(reader, policy, xb, lb, lam, args.R, args.max_jumps)
        # classifier keeps learning (cross-entropy) on whatever words were read
        loss_ce = F.cross_entropy(logits, ytr[b])
        opt_r.zero_grad()
        loss_ce.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 5.0)
        opt_r.step()

        with torch.no_grad():
            correct = (logits.argmax(-1) == ytr[b]).float()
            frac = nread.float() / lb.float()
            ep_ret = (2 * correct - 1) - lam * frac
        stats = {}
        if dec is not None:
            stats = pg_update(policy, opt_p, dec, ep_ret[dec["ep"]], args, args.algo)
        log.append({"u": u, "ret": ep_ret.mean().item(), "acc": correct.mean().item(),
                    "frac": frac.mean().item(), "ce": loss_ce.item(), **stats})

        if u % args.eval_every == 0 or u == n_updates:
            row = {"u": u, "episodes": u * args.batch, "time": time.time() - t0}
            for lv in curve_lams:
                c, f = evaluate_skim(reader, policy, Xv, Lv, yv, lv, args.R, args.max_jumps)
                row[f"acc@{lv}"] = c.mean().item()
                row[f"frac@{lv}"] = f.mean().item()
                row[f"ret@{lv}"] = ((2 * c - 1) - lv * f).mean().item()
            vlog.append(row)
            print(json.dumps(row), flush=True)

    torch.save({"reader": reader.state_dict(), "policy": policy.state_dict()}, os.path.join(run_dir, "model.pt"))

    # final evaluation on the full IMDB test set (greedy policy)
    eval_lams = EVAL_LAMS if cond else [lam_fixed]
    res = {"method": name, "algo": args.algo, "cond": cond, "lam": args.lam, "seed": args.seed,
           "args": vars(args), "test": {}, "train_time": time.time() - t0}
    outs = {}
    for lv in eval_lams:
        c, f = evaluate_skim(reader, policy, Xte, Lte, yte, lv, args.R, args.max_jumps)
        res["test"][str(lv)] = {"acc": c.mean().item(), "frac": f.mean().item(),
                                "words_read": (f * Lte.float()).mean().item()}
        outs[str(lv)] = {"correct": c.bool(), "frac": f.half()}
        print(json.dumps({"lam": lv, **res["test"][str(lv)]}), flush=True)
    torch.save(outs, os.path.join(run_dir, "test_outputs.pt"))

    # reading traces for 30 test reviews, for the qualitative figure
    traces = {}
    for lv in ([0.0, 0.25, 1.0] if cond else [lam_fixed]):
        reader.eval()
        lam = torch.full((30,), float(lv))
        logits, _, _, spans = run_episodes(reader, policy, Xte[:30], Lte[:30], lam, args.R, args.max_jumps,
                                           greedy=True, need_grad=False)
        traces[str(lv)] = {"spans": spans, "pred": logits.argmax(-1).tolist()}
    res["traces"] = traces
    res["train_log"] = log
    res["val_curve"] = vlog
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"))


if __name__ == "__main__":
    main()
