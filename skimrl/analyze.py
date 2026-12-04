"""Builds every table, statistic and figure of the report from runs/*/result.json and test_outputs.pt.

Outputs: results/summary.json, results/tables.md, report/report_latex/figures/*.png
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

RUNS, RES, FIG = "runs", "results", "report/report_latex/figures"
SEEDS = [0, 1]
FIXED_LAMS = ["0", "0.1", "0.25", "0.5", "1.0"]
TRAIN_LAMS = [0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0]
OOD_LAMS = [1.5, 2.0, 3.0]
CONDS = {"ppo": "ppo_cond", "reinforce": "reinforce_cond", "ppo_long": "ppo_cond_long"}
N_BOOT = 2000
C = {"cond_ppo": "#257de0", "fixed": "#f47230", "prefix": "#00b894", "cond_rf": "#6a4ce2",
     "jump": "#ee7fac", "full": "#191919", "long": "#008a17", "grid": "#e6e6e6", "text2": "#666666"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": C["grid"],
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
rng = np.random.RandomState(0)


def load(name, s):
    d = os.path.join(RUNS, f"{name}_s{s}")
    if not os.path.exists(os.path.join(d, "result.json")):
        return None, None
    return json.load(open(os.path.join(d, "result.json"))), torch.load(os.path.join(d, "test_outputs.pt"))


def per_review(outs, key=None):
    o = outs if key is None else outs[key]
    return o["correct"].numpy().astype(float), o["frac"].float().numpy()


def boot_ci(v):
    """95% bootstrap CI of the mean of per-review values v (already averaged over seeds)."""
    n = len(v)
    means = np.array([v[rng.randint(0, n, n)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows, lam=None):
    """rows: list over seeds of (correct, frac) arrays."""
    acc = np.array([r[0].mean() for r in rows])
    frac = np.array([r[1].mean() for r in rows])
    out = {"n_seeds": len(rows), "acc_mean": acc.mean(), "acc_std": acc.std(ddof=1) if len(rows) > 1 else 0.0,
           "frac_mean": frac.mean(), "frac_std": frac.std(ddof=1) if len(rows) > 1 else 0.0,
           "acc_ci": boot_ci(np.mean([r[0] for r in rows], axis=0)), "acc_seeds": acc.tolist(),
           "frac_seeds": frac.tolist()}
    if lam is not None:
        ret = np.array([(2 * r[0] - 1 - lam * r[1]).mean() for r in rows])
        out.update({"ret_mean": ret.mean(), "ret_std": ret.std(ddof=1) if len(rows) > 1 else 0.0,
                    "ret_seeds": ret.tolist()})
    return out


def curve_auc(fr, ac, lo, hi):
    """Normalised area under the piecewise-linear accuracy-vs-fraction-read curve on [lo, hi].
    Points are first reduced to their upper (Pareto) frontier."""
    o = np.argsort(fr)
    fr, ac = np.asarray(fr)[o], np.asarray(ac)[o]
    best = np.maximum.accumulate(ac)  # more reading never needs to be worse than less reading
    xs = np.linspace(lo, hi, 200)
    ys = np.interp(xs, fr, best)
    return float(np.trapezoid(ys, xs) / (hi - lo))


def hypervolume(fr, ac, ref_f=1.0, ref_a=0.5):
    """Area of the (fraction read, accuracy) region dominated by the points, relative to the reference
    point (read everything, chance accuracy), normalised by the maximum area (1.0 x 0.5).
    Less reading and higher accuracy are both better."""
    pts = sorted(zip(fr, ac))
    area, best = 0.0, ref_a
    for i, (f, a) in enumerate(pts):
        best = max(best, a)
        f_next = pts[i + 1][0] if i + 1 < len(pts) else ref_f
        area += max(0.0, f_next - f) * (best - ref_a)
    return area / ((ref_f - 0.0) * (1 - ref_a))


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    S = {}

    # ---------- supervised baselines ----------
    for name in ["full", "prefix50", "prefix100", "prefix200"]:
        rows = [per_review(load(name, s)[1]) for s in SEEDS if load(name, s)[0]]
        if rows:
            S[name] = summarize(rows)
    # LSTM-Jump reproduction (lambda = 0, jump cap N = 10)
    rows = [per_review(load("reinforce_lam0_N10", s)[1], "0.0") for s in SEEDS if load("reinforce_lam0_N10", s)[0]]
    if rows:
        S["lstm_jump"] = summarize(rows, 0.0)
    # fixed-lambda PPO agents
    S["fixed"] = {}
    fixed_rows = {}
    for l in FIXED_LAMS:
        rows = [per_review(load(f"ppo_lam{l}", s)[1], str(float(l))) for s in SEEDS if load(f"ppo_lam{l}", s)[0]]
        if rows:
            fixed_rows[l] = rows
            S["fixed"][l] = summarize(rows, float(l))
    # conditioned agents
    cond_rows = {}
    for algo in CONDS:
        S[f"cond_{algo}"] = {}
        cond_rows[algo] = {}
        loaded = [load(CONDS[algo], s) for s in SEEDS]
        loaded = [x for x in loaded if x[0]]
        for lam in TRAIN_LAMS + OOD_LAMS:
            rows = [per_review(o, str(lam)) for _, o in loaded]
            if rows:
                cond_rows[algo][lam] = rows
                S[f"cond_{algo}"][str(lam)] = summarize(rows, lam)

    # ---------- main comparison: conditioned vs fixed at the same lambda ----------
    S["matched"] = {}
    for algo in CONDS:
        S["matched"][algo] = {}
        for l in FIXED_LAMS:
            lam = float(l)
            if l not in fixed_rows or lam not in cond_rows[algo]:
                continue
            fr, cr = fixed_rows[l], cond_rows[algo][lam]
            ret_f = np.mean([2 * r[0] - 1 - lam * r[1] for r in fr], axis=0)
            ret_c = np.mean([2 * r[0] - 1 - lam * r[1] for r in cr], axis=0)
            acc_d = np.mean([r[0] for r in cr], axis=0) - np.mean([r[0] for r in fr], axis=0)
            frac_d = np.mean([r[1] for r in cr], axis=0) - np.mean([r[1] for r in fr], axis=0)
            d = ret_c - ret_f
            seed_c = [(2 * r[0] - 1 - lam * r[1]).mean() for r in cr]
            seed_f = [(2 * r[0] - 1 - lam * r[1]).mean() for r in fr]
            S["matched"][algo][l] = {
                "ret_diff": float(d.mean()), "ret_diff_ci": boot_ci(d),
                "acc_diff": float(acc_d.mean()), "acc_diff_ci": boot_ci(acc_d),
                "frac_diff": float(frac_d.mean()), "frac_diff_ci": boot_ci(frac_d),
                "welch_p_seeds": float(stats.ttest_ind(seed_c, seed_f, equal_var=False).pvalue)
                if len(seed_c) > 1 and len(seed_f) > 1 else None}

    # ---------- Soegaard check: agents vs first-N-words baseline at the same fraction read ----------
    pf = [(S[k]["frac_mean"], S[k]["acc_mean"]) for k in ["prefix50", "prefix100", "prefix200", "full"] if k in S]
    pf.sort()
    pfx, pfy = [p[0] for p in pf], [p[1] for p in pf]
    S["vs_prefix"] = {}
    if len(pf) >= 2:
        def gap(entry):
            return entry["acc_mean"] - float(np.interp(entry["frac_mean"], pfx, pfy))
        if "lstm_jump" in S:
            S["vs_prefix"]["lstm_jump"] = gap(S["lstm_jump"])
        for l, e in S["fixed"].items():
            S["vs_prefix"][f"fixed_{l}"] = gap(e)
        for algo in CONDS:
            for l, e in S[f"cond_{algo}"].items():
                S["vs_prefix"][f"cond_{algo}_{l}"] = gap(e)

    # ---------- AUC per seed on a common range ----------
    def seed_points(kind, s):
        if kind == "prefix":
            pts = []
            for k in ["prefix50", "prefix100", "prefix200", "full"]:
                r, o = load(k, s)
                if r:
                    c, f = per_review(o)
                    pts.append((f.mean(), c.mean()))
            return pts
        if kind == "fixed":
            pts = []
            for l in FIXED_LAMS:
                r, o = load(f"ppo_lam{l}", s)
                if r:
                    c, f = per_review(o, str(float(l)))
                    pts.append((f.mean(), c.mean()))
            return pts
        r, o = load(CONDS[kind], s)
        if not r:
            return []
        return [(per_review(o, str(l))[1].mean(), per_review(o, str(l))[0].mean()) for l in TRAIN_LAMS]

    kinds = ["prefix", "fixed", "ppo", "reinforce", "ppo_long"]
    allpts = {k: [seed_points(k, s) for s in SEEDS] for k in kinds}
    S["hv"] = {}
    for k in kinds:
        hv = [hypervolume([f for f, _ in p], [y for _, y in p]) for p in allpts[k] if len(p) >= 1]
        if hv:
            S["hv"][k] = {"mean": float(np.mean(hv)), "std": float(np.std(hv, ddof=1)) if len(hv) > 1 else 0.0,
                          "seeds": hv}

    # ---------- monotonicity of reading vs lambda ----------
    S["monotonic"] = {}
    for algo in CONDS:
        per_seed = []
        for s in SEEDS:
            r, o = load(CONDS[algo], s)
            if r:
                lams = TRAIN_LAMS + OOD_LAMS
                fr = [per_review(o, str(l))[1].mean() for l in lams]
                per_seed.append(float(stats.spearmanr(lams, fr).correlation))
        S["monotonic"][algo] = per_seed

    # ---------- stability: spread across seeds of the training objective ----------
    S["stability"] = {}
    for algo in CONDS:
        ss = [S[f"cond_{algo}"][str(l)]["ret_std"] for l in TRAIN_LAMS if str(l) in S[f"cond_{algo}"]]
        S["stability"][algo] = {"mean_seed_std_of_return": float(np.mean(ss)) if ss else None}

    json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    write_tables(S)
    make_figures(S)
    print(json.dumps({k: S[k] for k in ["matched", "hv", "monotonic", "stability"] if k in S},
                     indent=1, default=float))


def fmt(m, s, p=1, scale=100):
    return f"{m * scale:.{p}f} ± {s * scale:.{p}f}"


def write_tables(S):
    L = ["## Table: test accuracy and fraction read (mean ± std over seeds; 95% bootstrap CI of accuracy)\n",
         "| Method | λ | Accuracy (%) | 95% CI | Fraction read (%) | Objective 2acc−1−λf |", "|---|---|---|---|---|---|"]

    def row(name, lam, e):
        ret = f"{e['ret_mean']:.3f} ± {e['ret_std']:.3f}" if "ret_mean" in e else "–"
        L.append(f"| {name} | {lam} | {fmt(e['acc_mean'], e['acc_std'])} | "
                 f"[{e['acc_ci'][0] * 100:.1f}, {e['acc_ci'][1] * 100:.1f}] | {fmt(e['frac_mean'], e['frac_std'])} | {ret} |")

    for k, n in [("full", "LSTM, reads everything"), ("prefix50", "LSTM, first 50 words"),
                 ("prefix100", "LSTM, first 100 words"), ("prefix200", "LSTM, first 200 words")]:
        if k in S:
            row(n, "–", S[k])
    if "lstm_jump" in S:
        row("LSTM-Jump reproduction (REINFORCE, N=10)", 0, S["lstm_jump"])
    for l, e in S["fixed"].items():
        row("Fixed-λ agent (PPO)", l, e)
    for algo, n in [("ppo", "Conditioned agent (PPO)"), ("reinforce", "Conditioned agent (REINFORCE)"),
                    ("ppo_long", "Conditioned agent (PPO, 3x training)")]:
        for l, e in S[f"cond_{algo}"].items():
            row(n + (" [out of range]" if float(l) > 1 else ""), l, e)

    L += ["\n## Table: conditioned minus fixed-λ agent at the same λ (per-review paired bootstrap 95% CI)\n",
          "| Algo | λ | Δ objective | Δ accuracy (pts) | Δ fraction read (pts) | Welch p (seeds) |", "|---|---|---|---|---|---|"]
    for algo, d in S["matched"].items():
        for l, e in d.items():
            p = f"{e['welch_p_seeds']:.3f}" if e["welch_p_seeds"] is not None else "–"
            L.append(f"| {algo} | {l} | {e['ret_diff']:+.3f} [{e['ret_diff_ci'][0]:+.3f}, {e['ret_diff_ci'][1]:+.3f}] | "
                     f"{e['acc_diff'] * 100:+.1f} [{e['acc_diff_ci'][0] * 100:+.1f}, {e['acc_diff_ci'][1] * 100:+.1f}] | "
                     f"{e['frac_diff'] * 100:+.1f} [{e['frac_diff_ci'][0] * 100:+.1f}, {e['frac_diff_ci'][1] * 100:+.1f}] | {p} |")
    if "hv" in S:
        L += ["\n## Table: hypervolume (dominated area in fraction-read/accuracy space, ref. point f=1, acc=0.5; x100)\n",
              "| Method | Hypervolume (mean ± std over seeds) |", "|---|---|"]
        for k, n in [("prefix", "First-N-words LSTMs"), ("fixed", "5 fixed-λ PPO agents"),
                     ("ppo", "One conditioned agent (PPO)"), ("reinforce", "One conditioned agent (REINFORCE)"),
                     ("ppo_long", "One conditioned agent (PPO, 3x training)")]:
            if k in S["hv"]:
                L.append(f"| {n} | {S['hv'][k]['mean'] * 100:.2f} ± {S['hv'][k]['std'] * 100:.2f} |")
    L += ["\n## Accuracy gap to first-N-words curve at the same fraction read (pts)\n"]
    for k, v in S["vs_prefix"].items():
        L.append(f"- {k}: {v * 100:+.2f}")
    L += ["\n## Spearman correlation between λ and fraction read (per seed)\n"]
    for k, v in S["monotonic"].items():
        L.append(f"- {k}: {', '.join(f'{x:.3f}' for x in v)}")
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(L) + "\n")


def make_figures(S):
    # Figure 1: speed-accuracy trade-off
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pk = [k for k in ["prefix50", "prefix100", "prefix200", "full"] if k in S]
    ax.errorbar([S[k]["frac_mean"] * 100 for k in pk], [S[k]["acc_mean"] * 100 for k in pk],
                xerr=[S[k]["frac_std"] * 100 for k in pk], yerr=[S[k]["acc_std"] * 100 for k in pk],
                color=C["prefix"], marker="s", ms=6, capsize=3, label="First-N-words LSTMs (N=50,100,200,all)")
    for algo, col, lab in [("ppo", C["cond_ppo"], "One λ-conditioned agent (PPO)"),
                           ("reinforce", C["cond_rf"], "One λ-conditioned agent (REINFORCE)"),
                           ("ppo_long", C["long"], "One λ-conditioned agent (PPO, 3× training)")]:
        d = S[f"cond_{algo}"]
        ls = [l for l in TRAIN_LAMS if str(l) in d]
        if not ls:
            continue
        x = np.array([d[str(l)]["frac_mean"] for l in ls]) * 100
        y = np.array([d[str(l)]["acc_mean"] for l in ls]) * 100
        e = np.array([d[str(l)]["acc_std"] for l in ls]) * 100
        ax.plot(x, y, color=col, marker="o", ms=5, label=lab)
        ax.fill_between(x, y - e, y + e, color=col, alpha=0.15, lw=0)
        ood = [l for l in OOD_LAMS if str(l) in d]
        if ood and algo == "ppo":
            ax.plot([d[str(l)]["frac_mean"] * 100 for l in ood], [d[str(l)]["acc_mean"] * 100 for l in ood],
                    ls="none", marker="o", mfc="white", mec=col, ms=6, mew=1.5, label="PPO conditioned, λ>1 (unseen)")
    fx = [l for l in FIXED_LAMS if l in S["fixed"]]
    if fx:
        ax.errorbar([S["fixed"][l]["frac_mean"] * 100 for l in fx], [S["fixed"][l]["acc_mean"] * 100 for l in fx],
                    xerr=[S["fixed"][l]["frac_std"] * 100 for l in fx], yerr=[S["fixed"][l]["acc_std"] * 100 for l in fx],
                    ls="none", color=C["fixed"], marker="D", ms=7, capsize=3, label="5 separately trained fixed-λ agents (PPO)")
        offs = {"0": (8, -14), "0.1": (-4, 9), "0.25": (-30, 9), "0.5": (8, -14), "1.0": (-8, 9)}
        for l in fx:
            ax.annotate(f"λ={l}", (S["fixed"][l]["frac_mean"] * 100, S["fixed"][l]["acc_mean"] * 100),
                        textcoords="offset points", xytext=offs.get(l, (6, -12)), fontsize=8, color=C["text2"])
    if "lstm_jump" in S:
        e = S["lstm_jump"]
        ax.errorbar([e["frac_mean"] * 100], [e["acc_mean"] * 100], xerr=[e["frac_std"] * 100], yerr=[e["acc_std"] * 100],
                    color=C["jump"], marker="*", ms=12, capsize=3, ls="none", label="LSTM-Jump reproduction (λ=0, N=10)")
    ax.set_xlabel("Fraction of each review read (%)")
    ax.set_ylabel("IMDB test accuracy (%)")
    ax.set_title("Speed–accuracy trade-off (mean ± std over 2 seeds)", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.savefig(os.path.join(FIG, "tradeoff.png"))
    plt.close(fig)

    # Figure 2: reading vs lambda (conditioned agents), incl. unseen lambdas
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for algo, col, lab in [("ppo", C["cond_ppo"], "Conditioned (PPO)"), ("reinforce", C["cond_rf"], "Conditioned (REINFORCE)"),
                           ("ppo_long", C["long"], "Conditioned (PPO, 3× training)")]:
        d = S[f"cond_{algo}"]
        ls = [l for l in TRAIN_LAMS + OOD_LAMS if str(l) in d]
        if ls:
            y = np.array([d[str(l)]["frac_mean"] for l in ls]) * 100
            e = np.array([d[str(l)]["frac_std"] for l in ls]) * 100
            ax.errorbar(ls, y, yerr=e, color=col, marker="o", ms=5, capsize=3, label=lab)
    fx = [l for l in FIXED_LAMS if l in S["fixed"]]
    if fx:
        ax.errorbar([float(l) for l in fx], [S["fixed"][l]["frac_mean"] * 100 for l in fx],
                    yerr=[S["fixed"][l]["frac_std"] * 100 for l in fx], ls="none", marker="D", ms=6, capsize=3,
                    color=C["fixed"], label="Fixed-λ agents (PPO)")
    ax.axvspan(1.0, 3.05, color="#f2f2f2", lw=0)
    ax.set_xlabel("Reading cost λ given to the policy at test time (shaded: λ not seen in training)")
    ax.set_ylabel("Fraction read (%)")
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(os.path.join(FIG, "frac_vs_lambda.png"))
    plt.close(fig)

    # Figure 3: learning curves (validation objective) PPO vs REINFORCE, conditioned
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=False)
    for j, lv in enumerate([0.0, 0.25, 1.0]):
        ax = axes[j]
        for algo, col, lab in [("ppo", C["cond_ppo"], "PPO"), ("reinforce", C["cond_rf"], "REINFORCE")]:
            curves = []
            for s in SEEDS:
                r, _ = load(CONDS[algo], s)
                if r:
                    curves.append([(row["episodes"], row[f"ret@{lv}"]) for row in r["val_curve"]])
            if not curves:
                continue
            n = min(len(c) for c in curves)
            x = np.array([curves[0][i][0] for i in range(n)]) / 1000
            Y = np.array([[c[i][1] for i in range(n)] for c in curves])
            for yv in Y:
                ax.plot(x, yv, color=col, lw=0.8, alpha=0.35)
            ax.plot(x, Y.mean(0), color=col, label=lab)
        ax.set_title(f"λ = {lv}", fontsize=10, loc="left")
        ax.set_xlabel("Training episodes (thousands)")
        if j == 0:
            ax.set_ylabel("Validation objective\n2·acc − 1 − λ·f")
            ax.legend(fontsize=8)
    fig.suptitle("Conditioned agent learning curves (thin: individual seeds, thick: mean)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "learning_curves.png"))
    plt.close(fig)

    # Figure 4: reading maps for the conditioned PPO agent, seed 0
    r, _ = load("ppo_cond", 0)
    if r:
        Lte = json.load(open(os.path.join(RES, "test_lengths_first30.json")))  # lengths of the 30 traced reviews
        lams = ["0.0", "0.25", "1.0"]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
        for j, lv in enumerate(lams):
            ax = axes[j]
            tr = r["traces"][lv]
            for i in range(12):
                ax.barh(i, Lte[i], color="#eeeeee", height=0.7)
                for (a, b) in tr["spans"][i]:
                    ax.barh(i, b - a, left=a, color=C["cond_ppo"], height=0.7)
            ax.set_title(f"λ = {lv}", fontsize=10, loc="left")
            ax.set_xlabel("Word position")
            ax.grid(False)
            ax.invert_yaxis()
        axes[0].set_ylabel("Test review")
        fig.suptitle("Words read (blue) and skipped (grey) by one conditioned agent at three reading costs",
                     fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "reading_maps.png"))
        plt.close(fig)


if __name__ == "__main__":
    main()
