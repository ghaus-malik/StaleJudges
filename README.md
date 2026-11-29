# StaleJudges: Does a Learned World-Model Evaluator Go Stale as Driving Policies Change?

Teams often rank new driving policies inside a learned world model instead of running every candidate in the
real system. This repo tests what happens to that "judge" over a development timeline. Policies change
generation by generation (behaviour cloning, DAgger, reinforcement learning, then deliberately different
"far" variants), while the judge is either left alone or updated with a small budget of real episodes from each
new generation. We measure how well each judge state ranks each generation against the true success rate
measured over 150 real episodes in the MetaDrive simulator.

<p align="center">
  <img src="docs/media/side_by_side_10003.gif" width="760"/>
  <br/>
  <em>Held-out evaluation seed 10003, top-down view. Left: teacher policy (arrives). Middle: the same teacher with
  3 steps of action lag (leaves the road at step 34). Right: a "timid" DAgger policy (arrives).
  Full video: <code>docs/media/side_by_side_10003.mp4</code>.</em>
</p>

> **Summary of results (5 seeds per setting, all numbers measured).**
> * A judge trained only on generation-0 data ranks the generation-0 to 2 policies almost perfectly (pair
>   ranking accuracy 0.98 to 1.00). The same judge gets 0.12 on the far generation-4 policies.
> * It also ranks a PPO policy whose true success rate is **0.013** as the **best of all 25 policies**, in every
>   seed and under every update rule, until the judge has seen real PPO episodes.
> * After one update with 150 real PPO episodes, **uniform replay** drops that policy to rank 21 of 25 in all 5
>   seeds, and confidence-based replay drops it to rank 13.2 on average. **Naive fine-tuning and full retraining
>   still rank it first** in all 5 seeds.
> * Final ranking accuracy over all policies with 150 real episodes per update: uniform replay 0.717, confidence
>   replay 0.684, full retrain 0.533, naive fine-tune 0.483, "newer generation is better" baseline 0.355.
> * Confidence-based replay did **not** beat uniform replay in this setting.
> * This is a small study: one simulator, 25 policies, an MLP ensemble world model and short imagined rollouts.
>   See [Limitations](#7-limitations).

---

## Contents

1. [Task](#1-task)
2. [Policy lineage and true scores](#2-policy-lineage-and-true-scores)
3. [The judge](#3-the-judge)
4. [Update rules and metrics](#4-update-rules-and-metrics)
5. [Results](#5-results)
6. [Two bugs that changed the results](#6-two-bugs-that-changed-the-results)
7. [Limitations](#7-limitations)
8. [Reproducing](#8-reproducing)
9. [Repository structure](#9-repository-structure)

---

## 1. Task

| | |
|---|---|
| Simulator | MetaDrive 0.4.3, `map=3` (procedural 3-block maps), `traffic_density=0.1`, `horizon=1000` |
| Observation | 259-D state vector: 19 ego and navigation values, then 240 LiDAR beams |
| Action | `[steering, throttle/brake]` in [-1, 1]² |
| Success | the car reaches the destination without crashing or leaving the road |
| True score | success rate over 150 held-out evaluation seeds (10000 to 10149), never used for training |

## 2. Policy lineage and true scores

All policies observe only the 259-D state. The labels come from MetaDrive's built-in privileged PPO expert,
which uses its own observation and is used only as a teacher.

| Generation | What it is | Policies |
|---|---|---|
| G0 | day-one policies: an observation-only clone of the expert (512×512 MLP, 3 DAgger rounds), the clone with action noise 0.15 and 0.35, BC on 150 and 600 demos, an under-trained BC | 6 |
| G1 | one DAgger round from the G0 BC policies (plus one with action noise) | 5 |
| G2 | a second DAgger round | 5 |
| G3 | Stable-Baselines3 PPO from scratch, checkpoints at 0.5M, 1M, 2M and 3M steps | 4 |
| G4 | "far" policies with different behaviour: 3-step and 2-step action lag, steering bias, aggressive throttle, timid throttle | 5 |

True success over the 150 held-out seeds ([`results/true_scores/`](results/true_scores), bar chart in
[`results/figures/true_scores.png`](results/figures/true_scores.png)):

| Policy | Success | Policy | Success |
|---|---|---|---|
| privileged expert (reference, not ranked) | 0.627 | g2_dag2_bc25 | 0.620 |
| g0_teacher | 0.600 | g2_dag2_bc100 | 0.607 |
| g0_teacher_noise15 | 0.307 | g2_dag2_early | 0.593 |
| g0_teacher_noise35 | 0.127 | g2_dag2_bc25_s1 | 0.567 |
| g0_bc25 | 0.580 | g2_dag2_bc100_noise10 | 0.460 |
| g0_bc100 | 0.627 | g3_ppo_500k | 0.000 |
| g0_bc100_early | 0.587 | g3_ppo_1000k | 0.000 |
| g1_dag1_bc25 | 0.587 | g3_ppo_2000k | 0.013 |
| g1_dag1_bc100 | 0.627 | g3_ppo_3000k | 0.007 |
| g1_dag1_early | 0.613 | g4_teacher_lag3 | 0.127 |
| g1_dag1_bc25_s1 | 0.607 | g4_teacher_steerbias | 0.393 |
| g1_dag1_bc100_noise10 | 0.473 | g4_teacher_aggressive | 0.500 |
| | | g4_bc100_lag2 | 0.347 |
| | | g4_dag2_timid | **0.720** |

The PPO policies are weak. Their training reward rose from -3.5 (0.5M steps) to 197.9 (1M steps), then fell to
45.1 (3M steps), and they almost never reach the destination. We kept them because a weak policy that a judge
rates highly is exactly the failure this study is about. They are not meant as a strong RL baseline.

## 3. The judge

[`sj/worldmodel.py`](sj/worldmodel.py)

* **Model.** Ensemble of 5 MLPs. Each member embeds the action separately (2 → 64 → 64), concatenates it with the
  normalised observation and runs 4 hidden layers of 512 units (SiLU). It predicts the change in observation, 3
  event logits (crash, off-road, arrival) and a route-progress increment.
* **Loss.** Squared error on the observation change, with the 19 ego dimensions weighted 10×, plus 5 × binary
  cross-entropy on events and 0.5 × squared error on progress.
* **Scoring a policy.** The policy is run inside every member for H = 100 steps from a fixed pool of 1,150 real
  states (the 150 evaluation reset states plus 1,000 states from held-out generation-0 episodes). Survival is
  tracked from the event probabilities. The score is the predicted failures per unit of route progress, negated,
  so higher is better.
* **E0** is trained for 20 epochs on all generation-0 rollouts (150 episodes per policy).

## 4. Update rules and metrics

After each generation is released, the judge receives **B** real episodes from that generation (B = 50 or 150,
split evenly across its policies), and the update rule turns judge state E_k into E_{k+1}.

| Rule | Update |
|---|---|
| Frozen | E0 forever |
| Naive fine-tune | 2,000 gradient steps (lr 3e-4) on the new episodes only |
| Full retrain | retrain from scratch for 20 epochs on all real data so far (more compute, upper reference) |
| Uniform replay | 2,000 steps on new data mixed 50:50 with a uniform 10 % sample of old data |
| Confidence replay | same buffer size, 20 % of it kept for rare event transitions, the rest chosen by highest ensemble disagreement |

**Pair ranking accuracy (RPA).** For each pair of policies whose true success rates differ significantly
(two-proportion z-test, p < 0.05), we check whether the judge orders them correctly. A judge that ranks at random
gets about 0.5. Every judge state scores every policy, which gives a fidelity matrix of judge state × generation.
We also report Kendall's tau-b, forward accuracy (judge E_k on generation k+1, which it has never seen) and
backward transfer (final judge vs the judge right after learning each generation). Generation 3 has no
resolvable pairs inside it (all PPO policies are near 0), so its column is empty in the matrices, but PPO
policies still enter every all-policy comparison.

## 5. Results

All results are means over 5 seeds (seeds change world-model initialisation, data order and replay sampling).
Summaries: [`results/summary_B50.json`](results/summary_B50.json),
[`results/summary_B150.json`](results/summary_B150.json).

### 5.1 Ranking accuracy over all 25 policies

| Rule | B = 50, final judge | 95 % CI | B = 150, final judge | 95 % CI |
|---|---|---|---|---|
| Frozen (E0) | 0.408 | 0.348 to 0.468 | (same as B = 50) | |
| Naive fine-tune | 0.556 | 0.495 to 0.617 | 0.483 | 0.455 to 0.520 |
| Full retrain | 0.489 | 0.460 to 0.516 | 0.533 | 0.498 to 0.567 |
| Uniform replay | **0.585** | 0.470 to 0.727 | **0.717** | 0.572 to 0.847 |
| Confidence replay | 0.554 | 0.475 to 0.615 | 0.684 | 0.575 to 0.792 |
| "Newer generation is better" (no model) | 0.355 | | 0.355 | |

CIs are bootstrap intervals over the 5 seeds. With 5 seeds, the uniform and confidence replay intervals overlap
heavily, so we do not claim a difference between them.

<p align="center">
  <img src="results/figures/rpa_all_B150.png" width="520"/>
  <br/>
  <em>Ranking accuracy over all policies after each update (B = 150). The jump at E3 is the update on real PPO
  episodes.</em>
</p>

### 5.2 Where the stale judge fails

<p align="center">
  <img src="results/figures/scatter_E0.png" width="430"/>
  <img src="results/figures/matrix_frozen_B50.png" width="400"/>
  <br/>
  <em>Left: judge E0 score vs true success. The 1M and 2M PPO checkpoints get the best predicted scores while
  succeeding in 0 % and 1.3 % of real episodes. Right: the frozen judge's fidelity matrix. Generations 0 to 2 are
  ranked almost perfectly, generation 4 at 0.12.</em>
</p>

Rank of the best-scored PPO policy among all 25 policies (1 = judged best), mean over 5 seeds with the range in
brackets. E3 is the first judge state that has seen real PPO episodes.

| Rule | B | E0 to E2 | E3 | E4 |
|---|---|---|---|---|
| Frozen | n/a | 1 | 1 | 1 |
| Naive fine-tune | 50 | 1 | 1 | 1.2 [1 to 2] |
| Naive fine-tune | 150 | 1 | 1 | 1 |
| Full retrain | 50 / 150 | 1 | 1 | 1 |
| Uniform replay | 50 | 1 | 16.2 [7 to 21] | 3.6 [1 to 14] |
| Uniform replay | 150 | 1 | **21 [21 to 21]** | 11.0 [1 to 18] |
| Confidence replay | 50 | 1 | 1 | 1 |
| Confidence replay | 150 | 1 | 13.2 [3 to 21] | 7.0 [1 to 19] |

Two things stand out:

1. Only the replay rules learned from the PPO episodes that PPO fails. We did not find out why naive
   fine-tuning and full retraining, which also see those episodes, keep ranking PPO first.
2. After the next update (generation 4, no PPO data), the PPO rank falls back toward 1 under both replay rules.
   The judge partly forgets what it learned about PPO one update later.

### 5.3 Fidelity matrices

Final-judge row (E4), B = 150:

| Rule | G0 | G1 | G2 | G4 |
|---|---|---|---|---|
| Naive fine-tune | 1.00 | 1.00 | 1.00 | 0.40 |
| Full retrain | 0.98 | 1.00 | 1.00 | 0.45 |
| Uniform replay | 1.00 | 0.95 | 1.00 | 0.50 |
| Confidence replay | 1.00 | 0.95 | 1.00 | 0.30 |

Generation 4 is never ranked well, even after the judge sees its episodes (best 0.50). All matrices are in
[`results/figures/`](results/figures) (`matrix_<rule>_B<budget>.png`).

### 5.4 Compute

The policy lineage, true scores and rollouts took 13 minutes on 24 CPU workers. PPO took about 3M environment
steps on 12 environments. The final grid (45 timeline runs) used 4.25 GPU-hours in total, split over two GPUs:
28 s to 685 s per run.

## 6. Two bugs that changed the results

Both were found while debugging a first judge that gave every policy about 0.75 predicted success.

1. **Imagination drift.** With full 1,000-step imagined episodes, the open-loop error after 200 steps (0.039)
   was larger than the variance of the observations themselves (0.023). Late imagined states were noise. We
   switched to 100-step rollouts from a fixed pool of real states.
2. **The model ignored the action.** With a Gaussian negative log-likelihood loss, the model could raise its
   predicted variance instead of fitting, and it learned almost nothing from the action input. Held-out R² on
   the action-dependent dimensions was 0.10 with NLL and 0.83 with plain squared error. Two policies whose real
   next-state difference was 0.0026 had a predicted difference of 0.0000. With squared error, a separate action
   encoder and 10× weight on the ego dimensions, the predicted differences became 0.0097 and 0.0024 against real
   values of 0.0026 and 0.0024.

A third attempt did not work. Adding an exploration dataset (the teacher with held random action offsets,
[`scripts/01b_explore_data.py`](scripts/01b_explore_data.py)) to E0's training data did not improve ranking in a
pilot, so it is off in all reported runs (`SJ_EXPLORE=0`).

## 7. Limitations

* One simulator, one map family and 25 policies. The policies are small MLPs.
* The PPO generation is weak (best true success 0.013), so generation 3 tests "a bad policy the judge likes",
  not "a better policy the judge misses".
* 5 seeds. Several confidence intervals overlap, especially uniform vs confidence replay.
* The judge is an MLP ensemble on state vectors with 100-step imagination. A stronger world model (latent,
  recurrent, image-based) could behave differently.
* The start-state pool comes from generation-0 episodes, which may favour policies that behave like generation 0.
* We do not explain why naive fine-tuning and full retraining fail to learn the PPO failures.

## 8. Reproducing

Tested on Ubuntu with an NVIDIA GPU (CUDA 12.8), Python 3.10.

```bash
pip install -r requirements.txt          # keep numpy at 1.26.4
export OMP_NUM_THREADS=1                 # otherwise worker processes oversubscribe the CPU
SJ_WORKERS=24 python scripts/01_build_lineage.py       # expert demos, teacher, G0 to G2 and G4, true scores, rollouts
python scripts/02_train_ppo.py                         # G3 PPO checkpoints and registry_ppo.json
SJ_WORKERS=24 python scripts/01_build_lineage.py       # rerun: true scores and rollouts for the PPO policies
export OMP_NUM_THREADS=3 SJ_H=100 SJ_EXPLORE=0
python scripts/03_timeline.py --rules frozen,naive,retrain,replay_uni,replay_conf --seeds 0,1,2,3,4 --budgets 50
python scripts/03_timeline.py --rules naive,retrain,replay_uni,replay_conf --seeds 0,1,2,3,4 --budgets 150
python scripts/04_analyse.py --budget 50
python scripts/04_analyse.py --budget 150
python scripts/05_video.py               # top-down side-by-side videos
```

Every stage caches its outputs, so rerunning a script skips finished work. `data/` and `checkpoints/` are
not in the repo.

## 9. Repository structure

```
sj/common.py           environment, expert, policy wrappers (noise, bias, lag), parallel rollouts
sj/bc.py               behaviour cloning trainer
sj/worldmodel.py       ensemble world model, training, disagreement, imagination
sj/metrics.py          resolvable pairs, pair ranking accuracy, Kendall tau, bootstrap CIs
scripts/01_build_lineage.py   policies, true scores, real rollouts
scripts/01b_explore_data.py   exploration data (not used in reported runs)
scripts/02_train_ppo.py       PPO generation
scripts/03_timeline.py        judge timeline for each update rule
scripts/04_analyse.py         fidelity matrices, figures, tables
scripts/05_video.py           top-down videos
results/                      true scores, summaries, tables, figures, logs
docs/media/                   video
```

## License

MIT. See [LICENSE](LICENSE).
