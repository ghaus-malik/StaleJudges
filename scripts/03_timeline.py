"""Development timeline: rank each generation with a world-model judge, update it, repeat.

E_0 is trained on generation-0 rollouts only. After generation g is released, the judge
gets B real episodes from generation g (split across its policies) and an update rule
turns E_g into E_{g+1}. Every judge state scores every policy, so we get the full
fidelity matrix (judge state x generation).

Rules (all fine-tuning rules use the same steps and lr, so they are compute-matched):
  frozen      E_0 forever
  naive       fine-tune on the newest generation's episodes only
  retrain     retrain from scratch on all real data so far (upper reference, more compute)
  replay_uni  fine-tune on new data mixed 50:50 with a uniform 10% sample of old data
  replay_conf same buffer size, old transitions kept by ensemble disagreement, with a
              quota for rare event transitions (crash, off-road, arrival)
"""
import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sj.common import DATA, RES, EVAL_SEED0, N_EVAL, make_env, build_policy, load_json, save_json
from sj.worldmodel import Ensemble

FT_STEPS, FT_LR, E0_EPOCHS = 2000, 3e-4, 20
BUFFER_FRAC, EVENT_QUOTA = 0.10, 0.20
KEYS = ("obs", "act", "next_obs", "crash", "oor", "arrive", "prog", "done", "ep")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(RES, "timeline_log.txt"), "a") as f:
        f.write(msg + "\n")


def registry():
    reg = load_json(os.path.join(RES, "registry.json"))
    pp = os.path.join(RES, "registry_ppo.json")
    if os.path.exists(pp):
        reg += load_json(pp)
    return sorted(reg, key=lambda p: (p["gen"], p["id"]))


def start_states(reg):
    """Fixed pool of real start states, the same for every judge: the 150 evaluation
    reset states plus 1,000 states sampled at random times from generation-0 held-out
    episodes (the last 10 episodes of each generation-0 policy)."""
    p = os.path.join(DATA, "start_pool.npy")
    if os.path.exists(p):
        return np.load(p)
    env = make_env()
    S = np.stack([env.reset(seed=s)[0] for s in range(EVAL_SEED0, EVAL_SEED0 + N_EVAL)]).astype(np.float32)
    env.close()
    H = cat([load_rollouts(q["id"], 10, tail=True) for q in reg if q["gen"] == 0])
    rng = np.random.default_rng(123)
    pool = np.concatenate([S, H["obs"][rng.choice(len(H["obs"]), 1000, replace=False)]]).astype(np.float32)
    np.save(p, pool)
    return pool


def load_rollouts(pid, n_eps=None, tail=False):
    d = dict(np.load(os.path.join(DATA, "rollouts", f"{pid}.npz")))
    d = {k: d[k] for k in KEYS}
    if n_eps is not None:
        u = np.unique(d["ep"])
        keep = np.isin(d["ep"], u[-n_eps:] if tail else u[:n_eps])
        d = {k: v[keep] for k, v in d.items()}
    return d


def cat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in KEYS}


def take(D, idx):
    return {k: v[idx] for k, v in D.items()}


H_SHORT = int(os.environ.get("SJ_H", "50"))


def score_all(E, reg, S, policies):
    """Short imagined rollouts (H_SHORT steps) from a fixed pool of real states.
    The model is accurate for about 50 to 100 steps (open-loop error passes the data
    variance by step 200), so full-episode imagination is not used for ranking.
    Score = -(predicted failures per unit of route progress): over a whole route this
    rate decides whether the car arrives. Higher score = predicted better."""
    out = {}
    for p in reg:
        r = E.imagine(policies[p["id"]], S, horizon=H_SHORT)
        fail = r["crash"].mean(1)                      # per member
        prog = r["route_completion"].mean(1)
        rate = fail / np.maximum(prog, 1e-3)
        out[p["id"]] = dict(success=float(-rate.mean()), fail_prob=float(fail.mean()),
                            progress=float(prog.mean()), member_score=[float(-x) for x in rate])
    return out


def make_buffer(E, old, rule, rng):
    n_old = len(old["obs"])
    m = max(1, int(BUFFER_FRAC * n_old))
    if rule == "replay_uni":
        return take(old, rng.choice(n_old, m, replace=False))
    ev = np.where(old["crash"] | old["oor"] | old["arrive"])[0]
    q = min(len(ev), int(EVENT_QUOTA * m))
    keep_ev = rng.choice(ev, q, replace=False) if q < len(ev) else ev
    rest = np.setdiff1d(np.arange(n_old), keep_ev)
    dis = E.disagreement(take(old, rest))
    keep_rest = rest[np.argsort(-dis)[: m - len(keep_ev)]]
    return take(old, np.concatenate([keep_ev, keep_rest]))


def run(rule, seed, budget, reg, S, policies, gens, out_dir):
    path = os.path.join(out_dir, f"{rule}_B{budget}_s{seed}.json")
    if os.path.exists(path):
        return
    rng = np.random.default_rng(seed)
    D0 = cat([load_rollouts(p["id"]) for p in reg if p["gen"] == 0])
    if os.environ.get("SJ_EXPLORE", "0") == "1":
        # fixed exploration set (teacher with held random action offsets), same for every judge
        D0 = cat([D0, load_rollouts("explore")])
    E = Ensemble(seed=seed)
    E.train(D0, epochs=E0_EPOCHS, seed=seed, log=log)
    seen = [D0]
    # last 10 episodes per policy: never used for updates when B/len(policies) <= 40 (gen 0 is in-sample)
    held = {g: cat([load_rollouts(p["id"], 10, tail=True) for p in reg if p["gen"] == g]) for g in gens}
    states = []
    t0 = time.time()
    for k, g in enumerate(gens):
        # judge state k has seen real data from generations gens[:k+1]
        rec = dict(state=k, seen_gens=gens[: k + 1], scores=score_all(E, reg, S, policies),
                   one_step_error={str(gg): E.one_step_error(held[gg]) for gg in gens})
        states.append(rec)
        log(f"  {rule} B{budget} s{seed} state {k} scored ({time.time() - t0:.0f}s)")
        if k == len(gens) - 1:
            break
        g_next = gens[k + 1]
        pols = [p for p in reg if p["gen"] == g_next]
        per = max(1, budget // len(pols))
        new = cat([load_rollouts(p["id"], per) for p in pols])
        old = cat(seen)
        if rule == "frozen":
            pass
        elif rule == "naive":
            E.train(new, steps=FT_STEPS, lr=FT_LR, seed=seed + k)
        elif rule == "retrain":
            E.train(cat(seen + [new]), epochs=E0_EPOCHS, reinit=True, seed=seed + k)
        elif rule in ("replay_uni", "replay_conf"):
            buf = make_buffer(E, old, rule, rng)
            mix = cat([new, buf])
            w = np.concatenate([np.full(len(new["obs"]), 0.5 / len(new["obs"])),
                                np.full(len(buf["obs"]), 0.5 / len(buf["obs"]))])
            E.train(mix, steps=FT_STEPS, lr=FT_LR, weights=w, seed=seed + k)
        seen.append(new)
        if rule == "frozen":
            # frozen judge never changes: copy scores to the remaining states
            for kk in range(k + 1, len(gens)):
                states.append(dict(state=kk, seen_gens=gens[:1], scores=rec["scores"],
                                   one_step_error=rec["one_step_error"]))
            break
    save_json(dict(rule=rule, seed=seed, budget=budget, gens=gens, states=states), path)
    log(f"done {rule} B{budget} s{seed} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="frozen,naive,retrain,replay_uni,replay_conf")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--budgets", default="50")
    a = ap.parse_args()
    reg = registry()
    gens = sorted({p["gen"] for p in reg})
    S = start_states(reg)
    policies = {p["id"]: build_policy(p["spec"], seed=7) for p in reg}
    out_dir = os.environ.get("SJ_TL_DIR", os.path.join(RES, "timeline"))
    os.makedirs(out_dir, exist_ok=True)
    log(f"timeline: {len(reg)} policies, generations {gens}, {len(S)} start states")
    for b in [int(x) for x in a.budgets.split(",")]:
        for s in [int(x) for x in a.seeds.split(",")]:
            for r in a.rules.split(","):
                run(r, s, b, reg, S, policies, gens, out_dir)
