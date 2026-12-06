"""Graphique d'entraînement pour X (PNG 1600x900, fond sombre assorti à la vidéo).

    uv run --group media python scripts/plot_training.py --lang en

Gauche : loss d'entraînement (échelle log). Droite : % de frames identiques au
pixel près, sur 1 action et en boucle fermée sur 60 actions.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

TEXT = {
    "en": {
        "suptitle": "NeuralApp: training a neural network to be an app, on a MacBook M2",
        "loss": "Training loss (log scale)", "raw": "per 200 steps", "smooth": "smoothed",
        "acc": "Frames identical to the real app, pixel for pixel",
        "one": "1 action ahead", "roll": "60 actions, closed loop",
        "steps": "training steps", "note": "{m:.0f} min on Apple M2 · 11.5M parameters · 64×64 pixels",
        "ft": "fine-tuning:\nmore clicks on buttons", "dec": ".",
    },
    "fr": {
        "suptitle": "NeuralApp : entraîner un réseau de neurones à être une app, sur un MacBook M2",
        "loss": "Loss d'entraînement (échelle log)", "raw": "tous les 200 steps", "smooth": "lissée",
        "acc": "Frames identiques à la vraie app, au pixel près",
        "one": "1 action", "roll": "60 actions, en boucle fermée",
        "steps": "steps d'entraînement", "note": "{m:.0f} min sur Apple M2 · 11,5 M de paramètres · 64×64 pixels",
        "ft": "fine-tuning :\nplus de clics sur les boutons", "dec": ",",
    },
}

BG, FG, MUTED, GRID = "#0f1117", "#f0f0f5", "#9698a5", "#262a36"
S1, S2, S3 = "#338ced", "#e76624", "#00a888"

p = argparse.ArgumentParser()
p.add_argument("--lang", default="en", choices=list(TEXT))
p.add_argument("--out", default=None)
p.add_argument("--max-ft-step", type=int, default=None, help="tronquer le fine-tuning (ex. checkpoint publié)")
args = p.parse_args()
t = TEXT[args.lang]
out = args.out or f"outputs/training_curves_{args.lang}.png"

# Phase 1 (runs/) puis, si présent, le fine-tuning (runs_ft/) décalé à la suite.
steps, losses, evals, minutes, ft_start = [], [], [], 0.0, None
for d in ("runs", "runs_ft"):
    if not Path(d, "train_log.csv").exists():
        continue
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(Path(d, "train_log.csv")))]
    if d == "runs_ft" and args.max_ft_step:
        rows = [r for r in rows if r["step"] <= args.max_ft_step]
    if not rows:  # phase sans évaluation pour l'instant
        continue
    offset = steps[-1] if steps else 0
    if offset:
        ft_start = offset
    for line in open(Path(d, "train.log")):
        if m := re.search(r"step\s+(\d+)\s+loss\s+([\d.]+)", line):
            if offset and args.max_ft_step and int(m.group(1)) > args.max_ft_step:
                continue
            steps.append(offset + int(m.group(1)))
            losses.append(float(m.group(2)))
    for r in rows:
        r["step"] += offset
    evals += rows
    minutes += rows[-1]["elapsed_min"]
smooth, acc = [], None
for v in losses:
    acc = v if acc is None else 0.85 * acc + 0.15 * v
    smooth.append(acc)

plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 14, "text.color": FG, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": BG, "axes.facecolor": BG,
})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
fig.subplots_adjust(left=0.06, right=0.9, top=0.8, bottom=0.14, wspace=0.28)
fig.suptitle(t["suptitle"], x=0.06, y=0.94, ha="left", fontsize=24, fontweight="bold")
fig.text(0.06, 0.875, t["note"].format(m=minutes), ha="left", fontsize=15, color=MUTED)

kfmt = FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0")
for ax in (a1, a2):
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.xaxis.set_major_locator(MultipleLocator(5000))
    ax.xaxis.set_major_formatter(kfmt)
    ax.set_xlabel(t["steps"], labelpad=10)
    ax.set_xlim(0, max(steps[-1], evals[-1]["step"]))

a1.set_title(t["loss"], loc="left", fontsize=17, pad=14, color=FG)
a1.plot(steps, losses, color=S1, linewidth=1, alpha=0.35, label=t["raw"])
a1.plot(steps, smooth, color=S1, linewidth=2.5, label=t["smooth"])
a1.set_yscale("log")
a1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}".replace(".", t["dec"])))
a1.legend(frameon=False, loc="upper right", labelcolor=FG)

a2.set_title(t["acc"], loc="left", fontsize=17, pad=14, color=FG)
es = [e["step"] for e in evals]
for key, name, color in (("exact_frames", t["one"], S2), ("rollout_exact_frames", t["roll"], S3)):
    ys = [100 * e[key] for e in evals]
    a2.plot(es, ys, color=color, linewidth=2.5, label=name, marker="o", markersize=4)
    a2.annotate(f"{ys[-1]:.0f} %", (es[-1], ys[-1]), xytext=(10, 0), textcoords="offset points",
                va="center", color=FG, fontsize=15, fontweight="bold")
a2.set_ylim(0, 100)
a2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f} %"))
a2.legend(frameon=False, loc="upper left", labelcolor=FG)

if ft_start:
    for ax in (a1, a2):
        ax.axvline(ft_start, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    a2.text(ft_start + 400, 6, t["ft"], color=MUTED, fontsize=13, va="bottom")

fig.savefig(out, facecolor=BG)
print("->", out)
