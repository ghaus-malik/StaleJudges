"""Fixed exploration set for the world model: the teacher with random action offsets
held for 20 steps (on half of the segments), so actions vary beyond what the state
implies. Collected once on training seeds 8000..8399 and given to every judge."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sj.common import DATA, parallel_rollouts, summarize

if __name__ == "__main__":
    p = os.path.join(DATA, "rollouts", "explore.npz")
    spec = dict(type="mlp", ckpt="checkpoints/teacher.npz", perturb=dict(every=20, scale=(0.5, 0.6)))
    rows, T = parallel_rollouts(spec, range(8000, 8400), n_workers=int(os.environ.get("SJ_WORKERS", "24")), record=True)
    np.savez_compressed(p, **T)
    print("explore", summarize(rows), len(T["obs"]), flush=True)
