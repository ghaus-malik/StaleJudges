"""Build the policy lineage, true scores and real rollout data.

Stages (each cached on disk, rerun skips finished work):
  A  privileged expert demonstrations on training seeds
  B  'teacher': an obs-only clone of the expert, trained with DAgger
  C  generation 0 to 4 policies (BC, DAgger, PPO, broken variants)
  D  true scores on 150 held-out evaluation seeds, and real rollouts on training seeds
"""
import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sj.common import (DATA, CKPT, RES, EVAL_SEED0, N_EVAL, parallel_rollouts, summarize,
                       save_json, load_json)
from sj.bc import train_bc

W = int(os.environ.get("SJ_WORKERS", "40"))
EVAL_SEEDS = list(range(EVAL_SEED0, EVAL_SEED0 + N_EVAL))
LOG = os.path.join(RES, "build_log.txt")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    os.makedirs(RES, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def npz_save(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **d)


def cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def evaluate(spec, name):
    path = os.path.join(RES, "true_scores", f"{name}.json")
    if os.path.exists(path):
        return load_json(path)["summary"]
    rows, _ = parallel_rollouts(spec, EVAL_SEEDS, n_workers=W)
    s = summarize(rows)
    save_json(dict(name=name, spec=spec, summary=s, episodes=rows), path)
    log(f"true score {name}: success {s['success']:.3f} crash {s['crash']:.3f} "
        f"oor {s['out_of_road']:.3f} rc {s['route_completion']:.3f}")
    return s


def stage_expert():
    p = os.path.join(DATA, "expert_demos.npz")
    if os.path.exists(p):
        return dict(np.load(p))
    log("stage A: expert demos, 600 episodes, seeds 0..599, action noise 0.1, clean labels")
    rows, T = parallel_rollouts({"type": "expert", "noise": 0.1}, range(0, 600), n_workers=W, record=True)
    npz_save(p, T)
    log("expert demos", summarize(rows), "transitions", len(T["obs"]))
    evaluate({"type": "expert", "noise": 0.0}, "ref_privileged_expert")
    return T


def stage_teacher(D):
    p = os.path.join(CKPT, "teacher.npz")
    if os.path.exists(p):
        return
    log("stage B: teacher clone with DAgger (3 rounds)")
    data = {k: D[k] for k in ("obs", "expert")}
    stats = (D["obs"].mean(0), D["obs"].std(0) + 1e-3)
    np.savez(os.path.join(CKPT, "obs_stats.npz"), mu=stats[0], sd=stats[1])
    train_bc(data["obs"], data["expert"], p, hidden=(512, 512), epochs=40, obs_stats=stats, log=log)
    seed0 = 600
    for r, beta in enumerate([0.3, 0.1, 0.0]):
        rows, T = parallel_rollouts({"type": "mlp", "ckpt": "checkpoints/teacher.npz"},
                                    range(seed0, seed0 + 300), n_workers=W, record=True, label=True, beta=beta)
        seed0 += 300
        log(f"  dagger round {r} (beta {beta}) on-policy success {summarize(rows)['success']:.3f}")
        data = cat(data, {"obs": T["obs"], "expert": T["expert"]})
        train_bc(data["obs"], data["expert"], p, hidden=(512, 512), epochs=40, obs_stats=stats, log=log)
    npz_save(os.path.join(DATA, "teacher_dagger_data.npz"), data)


def dagger_from(base_ckpt, base_obs, base_act, out_ckpt, seed0, rounds, hidden=(256, 256), epochs=30, seed=0):
    stats = tuple(np.load(os.path.join(CKPT, "obs_stats.npz"))[k] for k in ("mu", "sd"))
    obs, act = base_obs, base_act
    ck = base_ckpt
    for r in range(rounds):
        rows, T = parallel_rollouts({"type": "mlp", "ckpt": ck}, range(seed0 + 100 * r, seed0 + 100 * (r + 1)),
                                    n_workers=W, record=True, label=True)
        obs = np.concatenate([obs, T["obs"]]); act = np.concatenate([act, T["expert"]])
        train_bc(obs, act, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", out_ckpt[r]),
                 hidden=hidden, epochs=epochs, obs_stats=stats, seed=seed, log=log)
        ck = out_ckpt[r]
    return obs, act


def stage_policies(D):
    reg_path = os.path.join(RES, "registry.json")
    if os.path.exists(reg_path):
        return load_json(reg_path)
    stats = tuple(np.load(os.path.join(CKPT, "obs_stats.npz"))[k] for k in ("mu", "sd"))
    ep = D["ep"]
    first150 = ep < 150
    log("stage C: generation 0 BC policies")
    ck = lambda n: os.path.join(CKPT, n)  # noqa: E731
    if not os.path.exists(ck("bc25.npz")):
        train_bc(D["obs"][first150], D["expert"][first150], ck("bc25.npz"), epochs=30, obs_stats=stats, log=log)
        train_bc(D["obs"], D["expert"], ck("bc100.npz"), epochs=30, obs_stats=stats, log=log)
        train_bc(D["obs"], D["expert"], ck("bc100_early.npz"), epochs=2, obs_stats=stats, log=log)
    log("stage C: generations 1 and 2 (DAgger from the BC policies)")
    if not os.path.exists(ck("dag2_bc25.npz")):
        dagger_from("checkpoints/bc25.npz", D["obs"][first150], D["expert"][first150],
                    ["checkpoints/dag1_bc25.npz", "checkpoints/dag2_bc25.npz"], 2000, 2)
        dagger_from("checkpoints/bc100.npz", D["obs"], D["expert"],
                    ["checkpoints/dag1_bc100.npz", "checkpoints/dag2_bc100.npz"], 2300, 2)
        dagger_from("checkpoints/bc100_early.npz", D["obs"], D["expert"],
                    ["checkpoints/dag1_early.npz", "checkpoints/dag2_early.npz"], 2600, 2, epochs=4)
        dagger_from("checkpoints/bc25.npz", D["obs"][first150], D["expert"][first150],
                    ["checkpoints/dag1_bc25_s1.npz", "checkpoints/dag2_bc25_s1.npz"], 2900, 2, seed=1)
    m = lambda c, **kw: dict(type="mlp", ckpt=f"checkpoints/{c}.npz", **kw)  # noqa: E731
    reg = [
        # generation 0: what a team has on day one
        dict(id="g0_teacher", gen=0, spec=m("teacher")),
        dict(id="g0_teacher_noise15", gen=0, spec=m("teacher", noise=0.15)),
        dict(id="g0_teacher_noise35", gen=0, spec=m("teacher", noise=0.35)),
        dict(id="g0_bc25", gen=0, spec=m("bc25")),
        dict(id="g0_bc100", gen=0, spec=m("bc100")),
        dict(id="g0_bc100_early", gen=0, spec=m("bc100_early")),
        # generation 1: one DAgger round
        dict(id="g1_dag1_bc25", gen=1, spec=m("dag1_bc25")),
        dict(id="g1_dag1_bc100", gen=1, spec=m("dag1_bc100")),
        dict(id="g1_dag1_early", gen=1, spec=m("dag1_early")),
        dict(id="g1_dag1_bc25_s1", gen=1, spec=m("dag1_bc25_s1")),
        dict(id="g1_dag1_bc100_noise10", gen=1, spec=m("dag1_bc100", noise=0.10)),
        # generation 2: second DAgger round
        dict(id="g2_dag2_bc25", gen=2, spec=m("dag2_bc25")),
        dict(id="g2_dag2_bc100", gen=2, spec=m("dag2_bc100")),
        dict(id="g2_dag2_early", gen=2, spec=m("dag2_early")),
        dict(id="g2_dag2_bc25_s1", gen=2, spec=m("dag2_bc25_s1")),
        dict(id="g2_dag2_bc100_noise10", gen=2, spec=m("dag2_bc100", noise=0.10)),
        # generation 3: reinforcement learning (filled in by 02_train_ppo.py)
        # generation 4: far policies, deliberately different behaviour
        dict(id="g4_teacher_lag3", gen=4, spec=m("teacher", lag=3)),
        dict(id="g4_teacher_steerbias", gen=4, spec=m("teacher", bias=(0.12, 0.0))),
        dict(id="g4_teacher_aggressive", gen=4, spec=m("teacher", bias=(0.0, 0.35))),
        dict(id="g4_bc100_lag2", gen=4, spec=m("bc100", lag=2)),
        dict(id="g4_dag2_timid", gen=4, spec=m("dag2_bc100", bias=(0.0, -0.45))),
    ]
    save_json(reg, reg_path)
    return reg


def stage_scores_and_data(reg):
    """True score for every policy, and real rollouts on training seeds for the world models.
    Generation 0 gets 150 recorded episodes per policy, later generations 50 per policy."""
    for i, p in enumerate(reg):
        evaluate(p["spec"], p["id"])
        dp = os.path.join(DATA, "rollouts", f"{p['id']}.npz")
        if not os.path.exists(dp):
            n = 150 if p["gen"] == 0 else 50
            base = 5000 + 200 * i
            rows, T = parallel_rollouts(p["spec"], range(base, base + n), n_workers=W, record=True)
            npz_save(dp, T)
            log(f"rollouts {p['id']}: {n} episodes, {len(T['obs'])} transitions, "
                f"train-seed success {summarize(rows)['success']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    os.makedirs(CKPT, exist_ok=True)
    D = stage_expert()
    stage_teacher(D)
    reg = stage_policies(D)
    pp = os.path.join(RES, "registry_ppo.json")
    if os.path.exists(pp):
        reg = reg + load_json(pp)   # generation 3 (PPO) from 02_train_ppo.py
    if a.stage in ("all", "scores"):
        stage_scores_and_data(reg)
    log("build done")
