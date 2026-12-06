"""Métriques : précision pas-à-pas et rollouts autorégressifs.

Le vrai test d'une "app neurale" est le rollout : on part de l'écran
initial, on applique une séquence d'actions, et le modèle tourne en boucle
sur ses propres prédictions, sans jamais revoir la vérité terrain.
"""

from __future__ import annotations

import numpy as np
import torch

from . import app


@torch.no_grad()
def eval_steps(model, val, device, bs=256):
    cur, act, nxt = val
    correct = total = correct_changed = n_changed = exact = 0
    for i in range(0, len(cur), bs):
        c, a, n = cur[i : i + bs].to(device), act[i : i + bs].to(device), nxt[i : i + bs].to(device)
        ok = model.predict(c, a) == n
        changed = c != n
        correct += ok.sum().item()
        total += ok.numel()
        correct_changed += (ok & changed).sum().item()
        n_changed += changed.sum().item()
        exact += ok.flatten(1).all(1).sum().item()
    return {
        "px_acc": correct / total,
        "changed_px_acc": correct_changed / max(1, n_changed),
        "exact_frames": exact / len(cur),
    }


def rollout_episodes(n_episodes=16, length=60, seed=777):
    rng = np.random.default_rng(seed)
    eps = [app.random_episode(rng, length) for _ in range(n_episodes)]
    frames = torch.from_numpy(np.stack([f for f, _ in eps]))  # (E, T+1, H, W)
    acts = torch.from_numpy(np.stack([a for _, a in eps]))  # (E, T, 3)
    return frames, acts


@torch.no_grad()
def rollout(model, frames, acts, device):
    """Rollout 100% neural depuis la première frame. Renvoie les prédictions (E, T+1, H, W)."""
    acts = acts.to(device)
    cur = frames[:, 0].to(device)
    preds = [cur]
    for t in range(acts.shape[1]):
        cur = model.predict(cur, acts[:, t])
        preds.append(cur)
    return torch.stack(preds, 1).cpu()


def eval_rollout(model, frames, acts, device):
    preds = rollout(model, frames, acts, device)
    exact = (preds == frames).flatten(2).all(2)[:, 1:]  # (E, T)
    # nombre de steps parfaits avant la première erreur, par épisode
    first_err = torch.where(exact.all(1), exact.shape[1], (~exact).float().argmax(1))
    return {
        "rollout_exact_frames": exact.float().mean().item(),
        "rollout_px_err": (preds != frames).float().mean().item(),
        "rollout_steps_before_error": first_err.float().mean().item(),
    }
