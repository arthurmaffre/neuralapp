"""Démo interactive : l'app neurale à côté de la vraie app.

    uv run python demo/server.py            # puis http://localhost:8765

Chaque action souris (déplacement ou clic) est envoyée aux deux apps :
  - l'app réelle exécute son code (app.step + app.render) ;
  - l'app neurale ne fait qu'appeler le modèle sur SA PROPRE frame précédente.
Aucun code applicatif n'est utilisé côté neural : tout l'écran est généré.

Le checkpoint est rechargé automatiquement s'il change sur disque (on peut
donc jouer avec le modèle pendant qu'il s'entraîne).
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch

from neuralapp import app
from neuralapp.model import load_checkpoint

ROOT = Path(__file__).resolve().parent


class Session:
    def __init__(self, ckpt_path: str, device: str):
        self.ckpt_path, self.device = ckpt_path, device
        self.model, self.ckpt_mtime, self.ckpt_step = None, None, None
        self.reset()

    def maybe_reload(self):
        try:
            mtime = os.path.getmtime(self.ckpt_path)
        except FileNotFoundError:
            return
        if mtime != self.ckpt_mtime:
            time.sleep(0.2)  # laisse torch.save finir d'écrire
            self.model, ckpt = load_checkpoint(self.ckpt_path, self.device)
            self.ckpt_mtime, self.ckpt_step = mtime, ckpt["step"]
            print(f"checkpoint chargé (step {self.ckpt_step})", flush=True)

    def reset(self):
        self.state = app.State()
        self.mouse = (32, 32)
        self.real = app.render(self.state, *self.mouse)
        self.neural = self.real.copy()
        self.n_steps = 0

    def sync(self):
        self.neural = self.real.copy()

    def step(self, x: int, y: int, click: bool):
        x, y = int(np.clip(x, 0, app.W - 1)), int(np.clip(y, 0, app.H - 1))
        self.state = app.step(self.state, x, y, click)
        self.mouse = (x, y)
        self.real = app.render(self.state, x, y)
        self.maybe_reload()
        t = time.perf_counter()
        if self.model is not None:
            frame = torch.from_numpy(self.neural)[None].to(self.device)
            act = torch.tensor([[x, y, int(click)]], device=self.device)
            self.neural = self.model.predict(frame, act)[0].cpu().numpy()
        self.latency_ms = (time.perf_counter() - t) * 1000
        self.n_steps += 1

    def payload(self):
        b64 = lambda a: base64.b64encode(a.astype(np.uint8).tobytes()).decode()
        return {
            "neural": b64(self.neural),
            "real": b64(self.real),
            "diff_px": int((self.neural != self.real).sum()),
            "model_step": self.ckpt_step,
            "latency_ms": round(getattr(self, "latency_ms", 0.0), 1),
            "n_steps": self.n_steps,
        }


STEP_RE = re.compile(r"step\s+(\d+)\s+loss\s+([\d.]+)\s+lr\s+([\d.e+-]+)\s+([\d.]+) it/s\s+eta\s+([\d.]+) min")


def training_metrics(runs: Path):
    """Lit runs/train.log (loss tous les 200 steps) et runs/train_log.csv (évaluations)."""
    out = {"total_steps": None, "loss": [], "evals": [], "it_s": None, "eta_min": None, "done": False}
    txt = runs / "train.log"
    if txt.exists():
        for line in txt.read_text().splitlines():
            if m := re.search(r"steps=(\d+)", line):
                out["total_steps"] = int(m.group(1))
            if m := STEP_RE.search(line):
                out["loss"].append([int(m.group(1)), float(m.group(2))])
                out["it_s"], out["eta_min"] = float(m.group(4)), float(m.group(5))
            if "terminé" in line:
                out["done"] = True
    evals = runs / "train_log.csv"
    if evals.exists():
        with open(evals) as f:
            out["evals"] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return out


class Handler(BaseHTTPRequestHandler):
    session: Session

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(200, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/metrics":
            self._json(training_metrics(ROOT.parent / "runs"))
        elif self.path == "/api/init":
            self.session.maybe_reload()
            self._json({"palette": app.PALETTE.tolist(), "size": app.W, **self.session.payload()})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        s = self.session
        if self.path == "/api/step":
            s.step(body["x"], body["y"], bool(body.get("click")))
        elif self.path == "/api/reset":
            s.reset()
        elif self.path == "/api/sync":
            s.sync()
        else:
            return self._send(404, b"not found", "text/plain")
        self._json(s.payload())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT.parent / "checkpoints" / "neuralapp.pt"))
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    Handler.session = Session(args.ckpt, args.device)
    Handler.session.maybe_reload()
    print(f"démo sur http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
