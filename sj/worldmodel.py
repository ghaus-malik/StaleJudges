"""MLP-ensemble world model used as a policy evaluator.

Each member maps (obs, action) to the next-observation change (squared-error fit), event
logits (crash, off-road, arrival) and a route-progress increment. A policy is scored by
running it inside the model from real start states and taking expected values:
survival is the product of (1 - P(event)) over steps, predicted success is the
survival-weighted arrival probability, and route completion is the survival-weighted
sum of predicted progress.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EV = ("crash", "oor", "arrive")


EGO_DIMS = 19      # MetaDrive state obs: 19 ego and navigation values, then 240 LiDAR beams
EGO_WEIGHT = 10.0  # the action mostly changes the ego values, so their error counts 10x
ACT_EMB = 64


class Member(nn.Module):
    def __init__(self, d_obs, d_act, hidden=512, layers=4):
        super().__init__()
        self.d_obs = d_obs
        # the action gets its own encoder so 2 inputs are not drowned out by 259
        self.act_enc = nn.Sequential(nn.Linear(d_act, ACT_EMB), nn.SiLU(), nn.Linear(ACT_EMB, ACT_EMB))
        mods, d = [], d_obs + ACT_EMB
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*mods)
        self.mu = nn.Linear(d, d_obs)
        self.logvar = nn.Linear(d, d_obs)
        self.ev = nn.Linear(d, 3)
        self.prog = nn.Linear(d, 1)

    def forward(self, x):
        o, a = x[..., : self.d_obs], x[..., self.d_obs:]
        h = self.body(torch.cat([o, self.act_enc(a)], -1))
        return self.mu(h), self.logvar(h).clamp(-8, 4), self.ev(h), self.prog(h).squeeze(-1)


class Ensemble:
    def __init__(self, n=5, d_obs=259, d_act=2, device="cuda", seed=0):
        torch.manual_seed(seed)
        self.n, self.device = n, device
        self.members = [Member(d_obs, d_act).to(device) for _ in range(n)]
        self.stats = None

    # ------------------------------------------------------------ data
    def fit_stats(self, D):
        d = D["next_obs"] - D["obs"]
        self.stats = dict(o_mu=D["obs"].mean(0), o_sd=D["obs"].std(0) + 1e-3,
                          d_mu=d.mean(0), d_sd=d.std(0) + 1e-4,
                          p_sd=float(D["prog"].std() + 1e-5),
                          o_lo=D["obs"].min(0), o_hi=D["obs"].max(0))

    def _tensors(self, D, idx):
        s = self.stats
        o = (D["obs"][idx] - s["o_mu"]) / s["o_sd"]
        x = np.concatenate([o, D["act"][idx]], 1)
        y = ((D["next_obs"][idx] - D["obs"][idx]) - s["d_mu"]) / s["d_sd"]
        ev = np.stack([D["crash"][idx], D["oor"][idx], D["arrive"][idx]], 1).astype(np.float32)
        pr = D["prog"][idx] / s["p_sd"]
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.device)  # noqa: E731
        return t(x), t(y), t(ev), t(pr)

    def loss(self, m, x, y, ev, pr):
        mu, lv, el, pp = m(x)
        w = torch.ones(y.shape[-1], device=y.device)
        w[:EGO_DIMS] = EGO_WEIGHT
        # plain weighted squared error: a Gaussian NLL let the model raise its variance
        # instead of fitting (held-out R2 on the last-action dims 0.10 vs 0.83 with MSE),
        # so the variance head is not trained. Uncertainty comes from ensemble disagreement.
        nll = (((y - mu) ** 2) * w).mean() / w.mean()
        bce = F.binary_cross_entropy_with_logits(el, ev)
        return nll + 5.0 * bce + 0.5 * F.mse_loss(pp, pr), (nll.item(), bce.item())

    def train(self, D, steps=None, epochs=None, lr=1e-3, batch=1024, weights=None, reinit=False, seed=0, log=None):
        """Train every member on D. Members see different bootstrap orders.
        steps: number of gradient steps per member (for fine-tuning); else epochs over D.
        weights: optional per-transition sampling probabilities (for replay mixes)."""
        if self.stats is None:
            self.fit_stats(D)
        n = len(D["obs"])
        if reinit:
            self.members = [Member(D["obs"].shape[1], D["act"].shape[1]).to(self.device) for _ in range(self.n)]
        if steps is None:
            steps = max(1, int(epochs * n / batch))
        rng = np.random.default_rng(seed)
        p = None if weights is None else weights / weights.sum()
        for mi, m in enumerate(self.members):
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            for it in range(steps):
                idx = rng.choice(n, size=min(batch, n), replace=True, p=p)
                l, (a, b) = self.loss(m, *self._tensors(D, idx))
                opt.zero_grad(); l.backward(); opt.step()
            if log is not None and mi == 0:
                log(f"    wm member0 steps {steps} nll {a:.3f} bce {b:.4f}")

    # ------------------------------------------------------------ uncertainty
    @torch.no_grad()
    def disagreement(self, D, batch=8192):
        """Per-transition ensemble disagreement: mean variance of members' predicted means
        (normalised units) plus variance of event probabilities."""
        out = []
        for i in range(0, len(D["obs"]), batch):
            idx = np.arange(i, min(i + batch, len(D["obs"])))
            x, _, _, _ = self._tensors(D, idx)
            mus, evs = [], []
            for m in self.members:
                mu, _, el, _ = m(x)
                mus.append(mu); evs.append(torch.sigmoid(el))
            mus, evs = torch.stack(mus), torch.stack(evs)
            out.append((mus.var(0).mean(-1) + 10.0 * evs.var(0).sum(-1)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def one_step_error(self, D, n_max=20000):
        idx = np.arange(min(n_max, len(D["obs"])))
        x, y, _, _ = self._tensors(D, idx)
        err = [((m(x)[0] - y) ** 2).mean().item() for m in self.members]
        return float(np.mean(err))

    # ------------------------------------------------------------ imagination
    @torch.no_grad()
    def imagine(self, policy, start_obs, horizon=1000):
        """Run policy inside each member from the same start states.
        Returns dict of arrays [members, starts]: success, route_completion, crash."""
        s = self.stats
        N, M, D = len(start_obs), self.n, start_obs.shape[1]
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.device)  # noqa: E731
        o_mu, o_sd, d_mu, d_sd = t(s["o_mu"]), t(s["o_sd"]), t(s["d_mu"]), t(s["d_sd"])
        lo, hi = t(s["o_lo"]), t(s["o_hi"])
        if hasattr(policy, "reset"):
            policy.reset()
        # all members run in parallel: obs has shape [M, N, D]
        obs = t(start_obs).unsqueeze(0).repeat(M, 1, 1)
        surv = torch.ones(M, N, device=self.device)
        succ = torch.zeros(M, N, device=self.device)
        rc = torch.zeros(M, N, device=self.device)
        crash = torch.zeros(M, N, device=self.device)
        for step in range(horizon):
            a = t(policy(obs.reshape(M * N, D).cpu().numpy())).reshape(M, N, -1)
            x = torch.cat([(obs - o_mu) / o_sd, a], -1)
            outs = [m(x[i]) for i, m in enumerate(self.members)]
            mu = torch.stack([o[0] for o in outs])
            pe = torch.sigmoid(torch.stack([o[2] for o in outs]))
            pp = torch.stack([o[3] for o in outs])
            succ += surv * pe[..., 2]
            crash += surv * (pe[..., 0] + pe[..., 1])
            rc += surv * pp * s["p_sd"]
            surv = surv * (1 - pe.sum(-1)).clamp(0, 1)
            obs = torch.maximum(torch.minimum(obs + mu * d_sd + d_mu, hi), lo)
            if step % 25 == 0 and surv.max().item() < 1e-3:
                break
        return dict(success=succ.cpu().numpy(), route_completion=rc.clamp(0, 1.2).cpu().numpy(),
                    crash=crash.clamp(0, 1).cpu().numpy())
