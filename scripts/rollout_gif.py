"""GIF de comparaison : vraie app | app neurale, sur des séquences d'actions aléatoires.

    uv run python scripts/rollout_gif.py

Le modèle tourne 100% en boucle fermée (il ne revoit jamais la vraie frame).
Le point blanc = position souris, rouge = clic.
"""

import argparse

import numpy as np
import torch
from PIL import Image

from neuralapp import app
from neuralapp.evaluate import eval_rollout, rollout, rollout_episodes
from neuralapp.model import load_checkpoint

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/neuralapp.pt")
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--length", type=int, default=80)
p.add_argument("--seed", type=int, default=2024)
p.add_argument("--out", default="outputs/rollout.gif")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, ckpt = load_checkpoint(args.ckpt, device)
frames, acts = rollout_episodes(args.episodes, args.length, seed=args.seed)
preds = rollout(model, frames, acts, device)
print(f"checkpoint step {ckpt['step']}:", eval_rollout(model, frames, acts, device))

S, GAP = 4, 6


def tile(idx, act):
    rgb = np.kron(app.to_rgb(idx), np.ones((S, S, 1), np.uint8))
    if act is not None:
        x, y, c = (int(v) for v in act)
        color = (230, 30, 30) if c else (255, 255, 255)
        cx, cy = x * S + S // 2, y * S + S // 2
        rgb[max(0, cy - 3) : cy + 3, max(0, cx - 3) : cx + 3] = (0, 0, 0)
        rgb[max(0, cy - 2) : cy + 2, max(0, cx - 2) : cx + 2] = color
    return rgb


gif = []
for t in range(args.length + 1):
    rows = []
    for e in range(args.episodes):
        a = acts[e, t - 1].numpy() if t > 0 else None
        real, neur = tile(frames[e, t].numpy(), a), tile(preds[e, t].numpy(), a)
        sep = np.full((real.shape[0], GAP, 3), 40, np.uint8)
        rows.append(np.concatenate([real, sep, neur], 1))
        rows.append(np.full((GAP, rows[-1].shape[1], 3), 40, np.uint8))
    gif.append(Image.fromarray(np.concatenate(rows[:-1], 0)))
gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=180, loop=0)
print("->", args.out, "(gauche = vraie app, droite = app neurale)")
