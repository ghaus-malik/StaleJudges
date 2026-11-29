"""Shared environment, policy and rollout code for StaleJudges.

Every policy is a function of the 259-D MetaDrive observation only, so the same
policy can drive in the real simulator and inside a learned world model.
The privileged MetaDrive expert is used only as a teacher (labels), never ranked.
"""
import os
import json
import numpy as np

OBS_DIM = 259
ACT_DIM = 2
TRAIN_SEED0 = 0          # seeds 0..4999 for data collection
EVAL_SEED0 = 10000       # seeds 10000..10149 for true scores (never used for training)
N_EVAL = 150
HORIZON = 1000

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "checkpoints")
RES = os.path.join(ROOT, "results")


def make_env(traffic_density=0.1):
    import logging
    from metadrive.envs import MetaDriveEnv
    cfg = dict(num_scenarios=20000, start_seed=0, use_render=False,
               traffic_density=traffic_density, map=3, horizon=HORIZON,
               log_level=logging.CRITICAL)
    return MetaDriveEnv(cfg)


def expert_action(env):
    from metadrive.examples.ppo_expert.numpy_expert import expert
    return np.clip(np.asarray(expert(env.agent, deterministic=True), dtype=np.float32), -1, 1)


# ---------------------------------------------------------------- policies
class MLPPolicy:
    """Deterministic MLP policy. Weights stored as .npz so workers need no torch."""

    def __init__(self, path):
        w = np.load(path)
        self.W = [w[f"W{i}"] for i in range(len(w.files) // 2 - 1)]
        self.b = [w[f"b{i}"] for i in range(len(w.files) // 2 - 1)]
        self.mu, self.sd = w["obs_mu"], w["obs_sd"]

    def __call__(self, obs):
        x = (np.asarray(obs, dtype=np.float32) - self.mu) / self.sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
        return np.tanh(x)


class SB3Policy:
    def __init__(self, path):
        from stable_baselines3 import PPO
        self.m = PPO.load(path, device="cpu")

    def __call__(self, obs):
        a, _ = self.m.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return np.clip(a, -1, 1)


class Wrapped:
    """Adds noise, a constant bias or an action lag to a base obs->action policy.

    Works on a single obs (real env) or a batch (world model). Lag keeps its own queue,
    call reset(batch) at the start of each episode or imagined batch.
    """

    def __init__(self, base, noise=0.0, bias=(0.0, 0.0), lag=0, seed=0, perturb=None):
        self.base, self.noise, self.bias, self.lag = base, noise, np.asarray(bias, np.float32), lag
        self.rng = np.random.default_rng(seed)
        self.q = None
        # perturb: dict(every=k, scale=(s_steer, s_throttle)) holds a random offset for k steps
        self.perturb, self.t, self.off = perturb, 0, np.zeros(2, np.float32)

    def reset(self, batch=None):
        self.q = []
        self.t = 0

    def __call__(self, obs):
        a = np.asarray(self.base(obs), dtype=np.float32) + self.bias
        if self.perturb:
            if self.t % self.perturb["every"] == 0:
                sc = np.asarray(self.perturb["scale"], np.float32)
                self.off = (self.rng.uniform(-1, 1, 2) * sc).astype(np.float32) * (self.rng.random() < 0.5)
            self.t += 1
            a = a + self.off
        if self.noise > 0:
            a = a + self.rng.normal(0, self.noise, size=a.shape).astype(np.float32)
        a = np.clip(a, -1, 1)
        if self.lag > 0:
            if self.q is None:
                self.q = []
            self.q.append(a)
            if len(self.q) <= self.lag:
                return np.zeros_like(a)
            return self.q.pop(0)
        return a


def build_policy(spec, seed=0):
    t = spec["type"]
    if t == "mlp":
        base = MLPPolicy(os.path.join(ROOT, spec["ckpt"]))
    elif t == "sb3":
        base = SB3Policy(os.path.join(ROOT, spec["ckpt"]))
    else:
        raise ValueError(t)
    return Wrapped(base, spec.get("noise", 0.0), spec.get("bias", (0.0, 0.0)), spec.get("lag", 0), seed,
                   spec.get("perturb"))


# ---------------------------------------------------------------- rollouts
def run_episodes(args):
    """Worker: run one policy (or the privileged expert) on a list of seeds.

    args = dict(spec, seeds, traffic, record, label, beta, seed)
      spec None or {"type": "expert", "noise": s} means the privileged expert.
      record: keep transitions. label: store expert action at each visited state (DAgger).
      beta: probability of executing the expert action instead of the policy (DAgger mixing).
    Returns (episode_rows, transitions or None).
    """
    import torch  # noqa: F401  (keeps thread settings consistent if SB3 loads)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec, seeds = args["spec"], args["seeds"]
    rng = np.random.default_rng(args.get("seed", 0))
    env = make_env(args.get("traffic", 0.1))
    is_expert = spec is None or spec.get("type") == "expert"
    pol = None if is_expert else build_policy(spec, args.get("seed", 0))
    rows, T = [], {k: [] for k in ("obs", "act", "next_obs", "crash", "oor", "arrive", "prog", "done", "expert", "ep")}
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        if pol is not None:
            pol.reset()
        done, n, last_rc = False, 0, 0.0
        while not done:
            need_label = args.get("label", False) or is_expert or args.get("beta", 0) > 0
            ea = expert_action(env) if need_label else None
            if is_expert:
                a = ea + rng.normal(0, spec.get("noise", 0.0) if spec else 0.0, 2).astype(np.float32)
                a = np.clip(a, -1, 1)
            else:
                a = pol(obs)
                if args.get("beta", 0) > 0 and rng.random() < args["beta"]:
                    a = ea
            nobs, r, te, tr, info = env.step(a)
            done = te or tr
            rc = float(info.get("route_completion", 0.0))
            if args.get("record", False):
                T["obs"].append(obs); T["act"].append(a); T["next_obs"].append(nobs)
                T["crash"].append(bool(info.get("crash", False)))
                T["oor"].append(bool(info.get("out_of_road", False)))
                T["arrive"].append(bool(info.get("arrive_dest", False)))
                T["prog"].append(rc - last_rc); T["done"].append(bool(done))
                T["expert"].append(ea if ea is not None else np.zeros(2, np.float32)); T["ep"].append(int(s))
            last_rc = rc
            obs = nobs
            n += 1
        rows.append(dict(seed=int(s), success=bool(info.get("arrive_dest", False)),
                         crash=bool(info.get("crash", False)), out_of_road=bool(info.get("out_of_road", False)),
                         route_completion=float(info.get("route_completion", 0.0)), length=n))
    env.close()
    if not args.get("record", False):
        return rows, None
    out = {k: np.asarray(v) for k, v in T.items()}
    for k in ("obs", "act", "next_obs", "expert", "prog"):
        out[k] = out[k].astype(np.float32)
    return rows, out


def parallel_rollouts(spec, seeds, n_workers=40, **kw):
    """Split seeds across processes. Returns (rows, merged transitions or None)."""
    import multiprocessing as mp
    seeds = list(seeds)
    chunks = [seeds[i::n_workers] for i in range(min(n_workers, len(seeds)))]
    jobs = [dict(spec=spec, seeds=c, seed=1000 + i, **kw) for i, c in enumerate(chunks)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(jobs)) as p:
        res = p.map(run_episodes, jobs)
    rows = sorted([r for rr, _ in res for r in rr], key=lambda r: r["seed"])
    if not kw.get("record", False):
        return rows, None
    keys = res[0][1].keys()
    merged = {k: np.concatenate([t[k] for _, t in res if t is not None and len(t[k])]) for k in keys}
    return rows, merged


def summarize(rows):
    s = np.array([r["success"] for r in rows], float)
    return dict(n=len(rows), success=float(s.mean()), crash=float(np.mean([r["crash"] for r in rows])),
                out_of_road=float(np.mean([r["out_of_road"] for r in rows])),
                route_completion=float(np.mean([r["route_completion"] for r in rows])))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)
