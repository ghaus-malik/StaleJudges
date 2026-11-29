"""Side-by-side top-down video of three policies on the same held-out road (seed 10003 by default).
Writes results/videos/side_by_side_<seed>.mp4 and a GIF for the README."""
import os, sys
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from sj.common import make_env, build_policy, RES, load_json

POLS = [("g0_teacher", "teacher (gen 0)"), ("g4_teacher_lag3", "teacher + 3-step lag (gen 4)"),
        ("g4_dag2_timid", "timid DAgger (gen 4)")]


def episode(spec, seed, max_steps=700):
    env = make_env(); pol = build_policy(spec, 0)
    o, _ = env.reset(seed=seed); pol.reset(); frames = []; status = "timeout"
    for t in range(max_steps):
        o, r, te, tr, info = env.step(pol(o))
        if t % 2 == 0:
            frames.append(np.asarray(env.render(mode="topdown", window=False, screen_size=(360, 360),
                                                scaling=4, film_size=(2000, 2000), target_agent_heading_up=True)))
        if te or tr:
            status = "ARRIVED" if info.get("arrive_dest") else ("CRASH" if info.get("crash") else "OFF ROAD")
            break
    env.close()
    return frames, status


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 10003
    reg = {p["id"]: p for p in load_json(os.path.join(RES, "registry.json"))}
    runs = []
    for pid, label in POLS:
        tsc = load_json(os.path.join(RES, "true_scores", f"{pid}.json"))["summary"]["success"]
        fr, st = episode(reg[pid]["spec"], seed)
        runs.append((fr, st, f"{label}  true success {tsc:.0%}"))
        print(pid, st, len(fr), flush=True)
    T = max(len(f) for f, _, _ in runs)
    out = []
    for t in range(T):
        tiles = []
        for fr, st, label in runs:
            img = Image.fromarray(fr[min(t, len(fr) - 1)].astype(np.uint8)).convert("RGB")
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, 360, 18], fill=(0, 0, 0)); d.text((4, 3), label, fill=(255, 255, 255))
            if t >= len(fr) - 1:
                d.rectangle([0, 330, 360, 360], fill=(0, 0, 0)); d.text((150, 338), st, fill=(255, 220, 0))
            tiles.append(np.asarray(img))
        out.append(np.concatenate(tiles, 1))
    os.makedirs(os.path.join(RES, "videos"), exist_ok=True)
    imageio.mimsave(os.path.join(RES, "videos", f"side_by_side_{seed}.mp4"), out, fps=10)
    small = [np.asarray(Image.fromarray(f).resize((720, 240))) for f in out[::2]]
    imageio.mimsave(os.path.join(RES, "videos", f"side_by_side_{seed}.gif"), small, duration=0.2, loop=0)
    print("video frames", len(out))
