"""Entraîne le modèle NeuralApp sur des transitions générées à la volée.

    uv run python scripts/train.py --steps 20000

Sauvegarde régulièrement checkpoints/neuralapp.pt (poids EMA), écrit le log
texte dans runs/train.log (loss moyenne tous les 200 steps) et les métriques
d'évaluation dans runs/train_log.csv. La démo web lit ces deux fichiers pour
tracer les courbes en direct.
"""

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neuralapp import data
from neuralapp.evaluate import eval_rollout, eval_steps, rollout_episodes
from neuralapp.model import NeuralApp

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--change-weight", type=float, default=5.0, help="poids en plus sur les pixels qui changent")
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--eval-every", type=int, default=1000)
p.add_argument("--out", default="checkpoints/neuralapp.pt")
p.add_argument("--log", default="runs/train_log.csv")
p.add_argument("--log-txt", default="runs/train.log")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default=None, help="checkpoint de départ (fine-tuning)")
p.add_argument("--widget-click-p", type=float, default=0.0, help="proba qu'un clic vise un widget")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

model = NeuralApp(patch=2, ch=(32, 64, 128, 256), blocks=(1, 2, 2, 2)).to(device)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
n_params = sum(p.numel() for p in model.parameters())
Path(args.log_txt).parent.mkdir(parents=True, exist_ok=True)
log_txt = open(args.log_txt, "w")


def say(msg):
    print(msg, flush=True)
    log_txt.write(msg + "\n")
    log_txt.flush()


say(f"device={device} params={n_params / 1e6:.2f}M steps={args.steps} bs={args.bs}")

val = data.validation_set(1024)
ro_frames, ro_acts = rollout_episodes(n_episodes=16, length=60)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.log).parent.mkdir(parents=True, exist_ok=True)
log_f = open(args.log, "w", newline="")
log = None


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


t0 = time.time()
run_loss = torch.zeros((), device=device)  # reste sur le GPU : pas de synchro à chaque step
for step in range(1, args.steps + 1):
    cur, act, nxt = (t.to(device) for t in data.make_batch(rng, args.bs, args.widget_click_p))
    for g in opt.param_groups:
        g["lr"] = lr_at(step)

    logits = model(cur, act)
    ce = F.cross_entropy(logits, nxt.long(), reduction="none")
    w = 1.0 + args.change_weight * (cur != nxt).float()
    loss = (ce * w).sum() / w.sum()

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - args.ema)

    run_loss += loss.detach()
    if step % 200 == 0:
        el = time.time() - t0
        say(f"step {step:6d}  loss {run_loss.item() / 200:.4f}  lr {lr_at(step):.2e}  {step / el:.1f} it/s  "
            f"eta {(args.steps - step) / (step / el) / 60:.1f} min")
        run_loss.zero_()

    if step % args.eval_every == 0 or step == args.steps:
        m = {"step": step, "elapsed_min": round((time.time() - t0) / 60, 2), "loss": round(loss.item(), 5)}
        m.update(eval_steps(ema, val, device))
        m.update(eval_rollout(ema, ro_frames, ro_acts, device))
        say("  eval " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
        if log is None:
            log = csv.DictWriter(log_f, fieldnames=list(m))
            log.writeheader()
        log.writerow(m)
        log_f.flush()
        torch.save({"model": ema.state_dict(), "config": ema.config, "step": step, "metrics": m}, args.out)

say(f"terminé en {(time.time() - t0) / 60:.1f} min -> {args.out}")
