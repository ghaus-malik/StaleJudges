"""Generation 3: PPO from scratch on MetaDrive's default reward (Stable-Baselines3).

Checkpoints at 0.5M, 1M, 2M and 3M steps become generation 3 policies. Training uses
scenario seeds 0..4999 only, so the evaluation seeds (10000+) are never seen.
"""
import os
import sys
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sj.common import CKPT, RES, DATA, save_json, summarize, parallel_rollouts, EVAL_SEED0, N_EVAL

STEPS = [500_000, 1_000_000, 2_000_000, 3_000_000]


def make_train_env(rank):
    def _f():
        from metadrive.envs import MetaDriveEnv
        return MetaDriveEnv(dict(num_scenarios=5000, start_seed=0, traffic_density=0.1, map=3,
                                 horizon=1000, log_level=logging.CRITICAL))
    return _f


def main():
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    n_env = int(os.environ.get("SJ_PPO_ENVS", "16"))
    env = VecMonitor(SubprocVecEnv([make_train_env(i) for i in range(n_env)], start_method="spawn"))
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024, batch_size=1024, n_epochs=10,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[256, 256]), device="cpu", verbose=0, seed=0)
    done = 0
    t0 = time.time()
    reg = []
    for s in STEPS:
        model.learn(total_timesteps=s - done, reset_num_timesteps=False)
        done = s
        path = os.path.join(CKPT, f"ppo_{s // 1000}k")
        model.save(path)
        ep = [e["r"] for e in model.ep_info_buffer]
        print(f"{time.strftime('%H:%M:%S')} ppo {s} steps, {time.time() - t0:.0f}s, mean ep reward "
              f"{np.mean(ep) if ep else float('nan'):.1f}", flush=True)
        reg.append(dict(id=f"g3_ppo_{s // 1000}k", gen=3,
                        spec=dict(type="sb3", ckpt=f"checkpoints/ppo_{s // 1000}k.zip")))
    env.close()
    save_json(reg, os.path.join(RES, "registry_ppo.json"))


if __name__ == "__main__":
    main()
