"""Behaviour cloning of obs -> expert action with a small MLP, exported to .npz."""
import numpy as np
import torch
import torch.nn as nn


def train_bc(obs, act, out_path, hidden=(256, 256), epochs=30, lr=3e-4, batch=1024, seed=0,
             device="cuda", obs_stats=None, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs = obs.astype(np.float32)
    act = np.clip(act.astype(np.float32), -0.999, 0.999)
    if obs_stats is None:
        mu, sd = obs.mean(0), obs.std(0) + 1e-3
    else:
        mu, sd = obs_stats
    X = torch.tensor((obs - mu) / sd, device=device)
    Y = torch.tensor(act, device=device)
    layers, d = [], obs.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers += [nn.Linear(d, act.shape[1])]
    net = nn.Sequential(*layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = torch.tanh(net(X[idx]))
            loss = ((pred - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep == epochs - 1 or ep % 10 == 0:
            log(f"  bc epoch {ep} mse {tot / n:.4f}")
    lin = [m for m in net if isinstance(m, nn.Linear)]
    save = {"obs_mu": mu.astype(np.float32), "obs_sd": sd.astype(np.float32)}
    for i, m in enumerate(lin):
        save[f"W{i}"] = m.weight.detach().cpu().numpy().T.astype(np.float32)
        save[f"b{i}"] = m.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(out_path, **save)
    return out_path
