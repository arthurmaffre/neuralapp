"""Planche de tous les écrans de la vraie app (vérification visuelle)."""
import numpy as np
from PIL import Image

from neuralapp import app

rng = np.random.default_rng(0)
tiles = []
for dark in (False, True):
    row = []
    for screen in range(5):
        s = app.State(screen=screen, counter=42, slider=7, paint_sel=1)
        s.toggles = [dark, True, False]
        s.paint = app.random_state(rng).paint
        # souris sur le premier widget utile, pour voir l'effet hover
        name, (x, y, w, h) = app.widgets(s)[-1 if screen else 0]
        row.append(app.to_rgb(app.render(s, x + w // 2, y + h // 2)))
    tiles.append(np.concatenate([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=128) for t in row], 1))
sheet = np.concatenate(tiles, 0)
Image.fromarray(sheet).resize((sheet.shape[1] * 5, sheet.shape[0] * 5), Image.NEAREST).save("outputs/app_screens.png")
print("ok", sheet.shape)
