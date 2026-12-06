"""Données d'entraînement générées à la volée par la vraie app.

Pas de dataset sur disque : chaque batch est fraîchement simulé
(~0.1 ms par exemple), donc des données infinies et aucun sur-apprentissage
possible. Un set de validation fixe (seed constante) mesure les progrès.

Chaque exemple = (frame, action=(x, y, clic), frame_suivante), tiré depuis un
état aléatoire de l'app (voir app.sample_transition).
"""

from __future__ import annotations

import numpy as np
import torch

from . import app


def make_batch(rng: np.random.Generator, batch_size: int, widget_click_p: float = 0.0):
    cur = np.empty((batch_size, app.H, app.W), np.uint8)
    nxt = np.empty_like(cur)
    act = np.empty((batch_size, 3), np.int64)
    for i in range(batch_size):
        cur[i], act[i], nxt[i] = app.sample_transition(rng, widget_click_p)
    return torch.from_numpy(cur), torch.from_numpy(act), torch.from_numpy(nxt)


def validation_set(n: int = 2048, seed: int = 12345):
    return make_batch(np.random.default_rng(seed), n)
