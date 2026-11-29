"""Fidelity matrices, forward and backward ranking accuracy, figures and a results table."""
import os
import sys
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sj.common import RES, load_json, save_json
from sj.metrics import rpa, tau, regret, bootstrap_ci

RULES = ["frozen", "naive", "retrain", "replay_uni", "replay_conf"]
NAMES = dict(frozen="Frozen", naive="Naive fine-tune", retrain="Full retrain",
             replay_uni="Uniform replay", replay_conf="Confidence replay")
FIG = os.path.join(RES, "figures")


def main(budget=50, tl_dir="timeline", tag=""):
    global FIG
    FIG = os.path.join(RES, "figures" + tag)
    os.makedirs(FIG, exist_ok=True)
    reg = load_json(os.path.join(RES, "registry.json"))
    if os.path.exists(os.path.join(RES, "registry_ppo.json")) and "noppo" not in tl_dir:
        reg += load_json(os.path.join(RES, "registry_ppo.json"))
    ts = {p["id"]: load_json(os.path.join(RES, "true_scores", f"{p['id']}.json"))["summary"] for p in reg}
    true = {k: v["success"] for k, v in ts.items()}
    ntrue = {k: v["n"] for k, v in ts.items()}
    gens = sorted({p["gen"] for p in reg})
    by_gen = {g: [p["id"] for p in reg if p["gen"] == g] for g in gens}
    all_ids = [p["id"] for p in reg]

    runs = {}
    for f in glob.glob(os.path.join(RES, tl_dir, f"*_B{budget}_s*.json")):
        d = load_json(f)
        runs.setdefault(d["rule"], []).append(d)

    summary = {}
    for rule in RULES:
        if rule not in runs:
            continue
        K = len(gens)
        A = np.full((len(runs[rule]), K, K), np.nan)       # RPA within generation j by judge state k
        Tall = np.full((len(runs[rule]), K), np.nan)        # tau over all policies
        Aall = np.full((len(runs[rule]), K), np.nan)
        for si, d in enumerate(runs[rule]):
            for st in d["states"]:
                k = st["state"]
                pred = {i: st["scores"][i]["success"] for i in all_ids}
                for j, g in enumerate(gens):
                    A[si, k, j] = rpa(true, pred, ntrue, by_gen[g])[0]
                Aall[si, k] = rpa(true, pred, ntrue, all_ids)[0]
                Tall[si, k] = tau(true, pred, all_ids)
        Am = np.nanmean(A, 0)
        # forward: judge state k ranking generation k+1 (never seen). backward: generations <= k.
        fwd = [Am[k, k + 1] for k in range(K - 1)]
        bwd_last = [Am[K - 1, j] for j in range(K - 1)]
        bwt = float(np.nanmean([Am[K - 1, j] - Am[j, j] for j in range(K - 1)]))
        summary[rule] = dict(matrix=Am.tolist(), forward=fwd, backward_final=bwd_last, bwt=bwt,
                             rpa_all_by_state=np.nanmean(Aall, 0).tolist(),
                             tau_all_by_state=np.nanmean(Tall, 0).tolist(),
                             rpa_all_final_ci=bootstrap_ci(Aall[:, -1]), seeds=len(runs[rule]))
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(Am, vmin=0.4, vmax=1.0, cmap="viridis")
        for k in range(K):
            for j in range(K):
                if not np.isnan(Am[k, j]):
                    ax.text(j, k, f"{Am[k, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if Am[k, j] < 0.75 else "black")
        ax.set_xticks(range(K)); ax.set_xticklabels([f"G{g}" for g in gens])
        ax.set_yticks(range(K)); ax.set_yticklabels([f"E{k}" for k in range(K)])
        ax.set_xlabel("generation ranked"); ax.set_ylabel("judge after k updates")
        ax.set_title(f"{NAMES[rule]} (B={budget})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label="pair ranking accuracy")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"matrix_{rule}_B{budget}.png"), dpi=160); plt.close(fig)

    # baseline: newer generation ranks higher (no model)
    gen_of = {p["id"]: p["gen"] for p in reg}
    base_gen = rpa(true, {i: gen_of[i] + 1e-6 * k for k, i in enumerate(all_ids)}, ntrue, all_ids)[0]

    # line plot: ranking accuracy over all policies after each judge state
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for rule in summary:
        ax.plot(range(len(gens)), summary[rule]["rpa_all_by_state"], marker="o", label=NAMES[rule])
    ax.axhline(base_gen, ls="--", c="gray", lw=1, label="'newer is better'")
    ax.set_xticks(range(len(gens))); ax.set_xticklabels([f"E{k}" for k in range(len(gens))])
    ax.set_ylabel("pair ranking accuracy, all policies"); ax.set_xlabel("judge state (updates so far)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"rpa_all_B{budget}.png"), dpi=160)
    plt.close(fig)

    # scatter for the frozen judge E0: predicted vs true success, coloured by generation
    if "frozen" in runs:
        st = runs["frozen"][0]["states"][0]["scores"]
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        for g in gens:
            xs = [true[i] for i in by_gen[g]]; ys = [st[i]["success"] for i in by_gen[g]]
            ax.scatter(xs, ys, label=f"G{g}", s=28)
        for i in all_ids:
            if gen_of[i] == max(gens) or "ppo" in i:
                ax.annotate(i.split("_", 1)[1], (true[i], st[i]["success"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("true success (150 real episodes)")
        ax.set_ylabel("judge E0 score\n(minus predicted failures per unit progress)")
        ax.set_title("Judge trained on generation 0 only", fontsize=10)
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "scatter_E0.png"), dpi=160)
        plt.close(fig)

    # true scores bar chart
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ids = sorted(all_ids, key=lambda i: (gen_of[i], i))
    ax.bar(range(len(ids)), [true[i] for i in ids], color=[f"C{gen_of[i]}" for i in ids])
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(ids, rotation=75, fontsize=6)
    ax.set_ylabel("true success rate"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "true_scores.png"), dpi=160); plt.close(fig)

    save_json(dict(budget=budget, newer_is_better_rpa=base_gen, rules=summary,
                   true_scores={i: ts[i] for i in ids}), os.path.join(RES, f"summary{tag}_B{budget}.json"))
    lines = ["| Rule | seeds | RPA all policies, E0 | RPA all policies, final | forward RPA (mean) | backward transfer |",
             "|---|---|---|---|---|---|"]
    for rule, s in summary.items():
        lines.append(f"| {NAMES[rule]} | {s['seeds']} | {s['rpa_all_by_state'][0]:.3f} | {s['rpa_all_by_state'][-1]:.3f} "
                     f"| {np.nanmean(s['forward']):.3f} | {s['bwt']:+.3f} |")
    lines.append(f"\n'Newer generation is better' baseline RPA: {base_gen:.3f}")
    open(os.path.join(RES, f"table{tag}_B{budget}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--dir", default="timeline")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.budget, a.dir, a.tag)
