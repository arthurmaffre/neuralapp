"""La "vraie" application, écrite en code classique.

Une mini-app pixel-art 64x64 dont chaque pixel est un index dans une palette
de couleurs. Elle sert de vérité terrain : on l'exécute avec des actions
souris aléatoires pour produire des paires (frame, action) -> frame suivante,
et le modèle neural apprend à la remplacer entièrement.

Écrans :
  0 home      grille de 4 icônes qui ouvrent les mini-apps
  1 counter   compteur 0..99 avec boutons -, +, RST
  2 switches  3 interrupteurs (DARK = mode sombre global, WIFI, SND)
  3 paint     grille 8x8 à colorier + 4 couleurs + bouton CLR
  4 slider    curseur 0..10 avec affichage numérique et barres

Attention : l'état n'est PAS entièrement visible. Sur l'accueil, la valeur
du compteur, le dessin, le slider ou les interrupteurs WIFI/SND ne sont pas à
l'écran. Un modèle qui ne voit que la frame courante ne peut donc pas deviner
ce qui s'affichera en ouvrant une mini-app : il lui faut une mémoire.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

H = W = 64

# fmt: off
PALETTE = np.array([
    (245, 245, 240),  # 0  BG_LIGHT
    (30, 30, 40),     # 1  TEXT_DARK
    (28, 30, 46),     # 2  BG_DARK
    (232, 232, 238),  # 3  TEXT_LIGHT
    (205, 210, 222),  # 4  BAR_LIGHT
    (62, 66, 92),     # 5  BAR_DARK
    (60, 120, 220),   # 6  BLUE
    (120, 170, 250),  # 7  BLUE_HOVER
    (60, 180, 90),    # 8  GREEN
    (240, 150, 50),   # 9  ORANGE
    (150, 90, 210),   # 10 PURPLE
    (220, 60, 60),    # 11 RED
    (150, 150, 162),  # 12 GRAY
    (255, 255, 255),  # 13 WHITE
    (245, 210, 60),   # 14 YELLOW
], dtype=np.uint8)
# fmt: on
NUM_COLORS = len(PALETTE)

BG_LIGHT, TEXT_DARK, BG_DARK, TEXT_LIGHT, BAR_LIGHT, BAR_DARK = range(6)
BLUE, BLUE_HOVER, GREEN, ORANGE, PURPLE, RED, GRAY, WHITE, YELLOW = range(6, 15)

PAINT_COLORS = (RED, BLUE, GREEN, YELLOW)  # grille : 0 = vide, i+1 = PAINT_COLORS[i]


@dataclass(frozen=True)
class Theme:
    bg: int
    text: int
    bar: int


LIGHT = Theme(BG_LIGHT, TEXT_DARK, BAR_LIGHT)
DARK = Theme(BG_DARK, TEXT_LIGHT, BAR_DARK)

# --------------------------------------------------------------------------
# Police pixel 3x5
# --------------------------------------------------------------------------
_FONT_ROWS = {
    "A": [".#.", "#.#", "###", "#.#", "#.#"], "B": ["##.", "#.#", "##.", "#.#", "##."],
    "C": [".##", "#..", "#..", "#..", ".##"], "D": ["##.", "#.#", "#.#", "#.#", "##."],
    "E": ["###", "#..", "##.", "#..", "###"], "F": ["###", "#..", "##.", "#..", "#.."],
    "G": [".##", "#..", "#.#", "#.#", ".##"], "H": ["#.#", "#.#", "###", "#.#", "#.#"],
    "I": ["###", ".#.", ".#.", ".#.", "###"], "J": ["..#", "..#", "..#", "#.#", ".#."],
    "K": ["#.#", "#.#", "##.", "#.#", "#.#"], "L": ["#..", "#..", "#..", "#..", "###"],
    "M": ["#.#", "###", "###", "#.#", "#.#"], "N": ["##.", "#.#", "#.#", "#.#", "#.#"],
    "O": [".#.", "#.#", "#.#", "#.#", ".#."], "P": ["##.", "#.#", "##.", "#..", "#.."],
    "Q": [".#.", "#.#", "#.#", "##.", ".##"], "R": ["##.", "#.#", "##.", "#.#", "#.#"],
    "S": [".##", "#..", ".#.", "..#", "##."], "T": ["###", ".#.", ".#.", ".#.", ".#."],
    "U": ["#.#", "#.#", "#.#", "#.#", "###"], "V": ["#.#", "#.#", "#.#", "#.#", ".#."],
    "W": ["#.#", "#.#", "###", "###", "#.#"], "X": ["#.#", "#.#", ".#.", "#.#", "#.#"],
    "Y": ["#.#", "#.#", ".#.", ".#.", ".#."], "Z": ["###", "..#", ".#.", "#..", "###"],
    "0": ["###", "#.#", "#.#", "#.#", "###"], "1": [".#.", "##.", ".#.", ".#.", "###"],
    "2": ["##.", "..#", ".#.", "#..", "###"], "3": ["##.", "..#", ".#.", "..#", "##."],
    "4": ["#.#", "#.#", "###", "..#", "..#"], "5": ["###", "#..", "##.", "..#", "##."],
    "6": [".##", "#..", "###", "#.#", "###"], "7": ["###", "..#", ".#.", ".#.", ".#."],
    "8": ["###", "#.#", "###", "#.#", "###"], "9": ["###", "#.#", "###", "..#", "##."],
    "<": ["..#", ".#.", "#..", ".#.", "..#"], "+": ["...", ".#.", "###", ".#.", "..."],
    "-": ["...", "...", "###", "...", "..."], " ": ["...", "...", "...", "...", "..."],
}
FONT = {
    ch: np.array([[c == "#" for c in r] for r in rows], dtype=bool)
    for ch, rows in _FONT_ROWS.items()
}


def text_width(s: str, scale: int = 1) -> int:
    return (4 * len(s) - 1) * scale


def draw_text(img, s, x, y, color, scale=1):
    for i, ch in enumerate(s):
        g = FONT[ch]
        if scale > 1:
            g = np.kron(g, np.ones((scale, scale), dtype=bool))
        gx = x + i * 4 * scale
        sub = img[y : y + g.shape[0], gx : gx + g.shape[1]]
        sub[g[: sub.shape[0], : sub.shape[1]]] = color


def draw_text_centered(img, s, rect, color, scale=1):
    x, y, w, h = rect
    tw, th = text_width(s, scale), 5 * scale
    draw_text(img, s, x + (w - tw) // 2, y + (h - th) // 2, color, scale)


def draw_rect(img, rect, color):
    x, y, w, h = rect
    img[y : y + h, x : x + w] = color


def draw_round_rect(img, rect, color, bg):
    x, y, w, h = rect
    img[y : y + h, x : x + w] = color
    for cx, cy in ((x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)):
        img[cy, cx] = bg


def draw_outline(img, rect, color):
    x, y, w, h = rect
    img[y, x : x + w] = color
    img[y + h - 1, x : x + w] = color
    img[y : y + h, x] = color
    img[y : y + h, x + w - 1] = color


# --------------------------------------------------------------------------
# État et layout
# --------------------------------------------------------------------------
HOME, COUNTER, SWITCHES, PAINT, SLIDER = range(5)
SCREEN_TITLES = ("HOME", "COUNT", "SWITCH", "PAINT", "SLIDER")


@dataclass
class State:
    screen: int = HOME
    counter: int = 0
    toggles: list = field(default_factory=lambda: [False, False, False])
    paint: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.uint8))
    paint_sel: int = 0
    slider: int = 5

    def copy(self) -> "State":
        return State(
            self.screen, self.counter, list(self.toggles), self.paint.copy(),
            self.paint_sel, self.slider,
        )

    @property
    def theme(self) -> Theme:
        return DARK if self.toggles[0] else LIGHT


BACK = ("back", (1, 1, 10, 8))
HOME_WIDGETS = [
    ("open_counter", (6, 15, 22, 20)),
    ("open_switches", (36, 15, 22, 20)),
    ("open_paint", (6, 39, 22, 20)),
    ("open_slider", (36, 39, 22, 20)),
]
HOME_ICONS = {  # nom -> (couleur, label)
    "open_counter": (BLUE, "CNT"),
    "open_switches": (GREEN, "SWI"),
    "open_paint": (ORANGE, "PNT"),
    "open_slider": (PURPLE, "SLD"),
}
COUNTER_WIDGETS = [
    ("dec", (8, 32, 20, 15)),
    ("inc", (36, 32, 20, 15)),
    ("reset", (20, 51, 24, 9)),
]
SWITCH_ROWS = (13, 29, 45)
SWITCH_LABELS = ("DARK", "WIFI", "SND")
SWITCH_WIDGETS = [(f"toggle{i}", (2, ry, 60, 14)) for i, ry in enumerate(SWITCH_ROWS)]
PAINT_WIDGETS = [(f"sel{i}", (4 + 9 * i, 12, 8, 7)) for i in range(4)] + [
    ("clear", (44, 12, 17, 7)),
    ("canvas", (12, 22, 40, 40)),
]
SLIDER_TRACK_X0, SLIDER_TRACK_W = 8, 48
SLIDER_WIDGETS = [("slide", (6, 25, 52, 13))]


def widgets(s: State):
    if s.screen == HOME:
        return HOME_WIDGETS
    return [BACK] + {
        COUNTER: COUNTER_WIDGETS,
        SWITCHES: SWITCH_WIDGETS,
        PAINT: PAINT_WIDGETS,
        SLIDER: SLIDER_WIDGETS,
    }[s.screen]


def _inside(rect, mx, my):
    x, y, w, h = rect
    return x <= mx < x + w and y <= my < y + h


def hit(s: State, mx: int, my: int):
    for name, rect in widgets(s):
        if _inside(rect, mx, my):
            return name
    return None


def slider_value_from_x(mx: int) -> int:
    v = round((mx - SLIDER_TRACK_X0) * 10 / (SLIDER_TRACK_W - 1))
    return int(min(10, max(0, v)))


# --------------------------------------------------------------------------
# Logique : step(state, action) -> nouvel état
# --------------------------------------------------------------------------
def step(s: State, mx: int, my: int, click: bool) -> State:
    s = s.copy()
    if not click:
        return s
    w = hit(s, mx, my)
    if w is None:
        return s
    if w == "back":
        s.screen = HOME
    elif w.startswith("open_"):
        s.screen = {"counter": COUNTER, "switches": SWITCHES, "paint": PAINT, "slider": SLIDER}[w[5:]]
    elif w == "inc":
        s.counter = min(99, s.counter + 1)
    elif w == "dec":
        s.counter = max(0, s.counter - 1)
    elif w == "reset":
        s.counter = 0
    elif w.startswith("toggle"):
        i = int(w[-1])
        s.toggles[i] = not s.toggles[i]
    elif w.startswith("sel"):
        s.paint_sel = int(w[-1])
    elif w == "clear":
        s.paint[:] = 0
    elif w == "canvas":
        cx, cy = (mx - 12) // 5, (my - 22) // 5
        c = s.paint_sel + 1
        s.paint[cy, cx] = 0 if s.paint[cy, cx] == c else c
    elif w == "slide":
        s.slider = slider_value_from_x(mx)
    return s


# --------------------------------------------------------------------------
# Rendu : render(state, souris) -> image 64x64 d'indices de palette
# --------------------------------------------------------------------------
def render(s: State, mx: int, my: int) -> np.ndarray:
    th = s.theme
    img = np.full((H, W), th.bg, dtype=np.uint8)
    hov = hit(s, mx, my)

    # barre de titre
    img[0:10, :] = th.bar
    title = SCREEN_TITLES[s.screen]
    draw_text(img, title, (W - text_width(title)) // 2 + (3 if s.screen != HOME else 0), 3, th.text)
    if s.screen != HOME:
        draw_round_rect(img, BACK[1], BLUE_HOVER if hov == "back" else BLUE, th.bar)
        draw_text_centered(img, "<", BACK[1], WHITE)

    if s.screen == HOME:
        for name, rect in HOME_WIDGETS:
            color, label = HOME_ICONS[name]
            if hov == name:
                x, y, w, h = rect
                draw_outline(img, (x - 1, y - 1, w + 2, h + 2), th.text)
            draw_round_rect(img, rect, color, th.bg if hov != name else th.text)
            draw_text_centered(img, label, rect, WHITE)

    elif s.screen == COUNTER:
        panel = (14, 13, 36, 16)
        draw_round_rect(img, panel, th.bar, th.bg)
        draw_text_centered(img, str(s.counter), panel, th.text, scale=2)
        for name, rect in COUNTER_WIDGETS:
            draw_round_rect(img, rect, BLUE_HOVER if hov == name else BLUE, th.bg)
            label = {"dec": "-", "inc": "+", "reset": "RST"}[name]
            draw_text_centered(img, label, rect, WHITE, scale=1 if name == "reset" else 2)

    elif s.screen == SWITCHES:
        for i, (name, rect) in enumerate(SWITCH_WIDGETS):
            ry = rect[1]
            if hov == name:
                draw_round_rect(img, rect, th.bar, th.bg)
            draw_text(img, SWITCH_LABELS[i], 6, ry + 5, th.text)
            on = s.toggles[i]
            bgc = th.bar if hov == name else th.bg
            draw_round_rect(img, (40, ry + 4, 16, 7), GREEN if on else GRAY, bgc)
            draw_rect(img, (50 if on else 41, ry + 5, 5, 5), WHITE)

    elif s.screen == PAINT:
        for i in range(4):
            name, rect = PAINT_WIDGETS[i]
            x, y, w, h = rect
            if s.paint_sel == i:
                draw_outline(img, (x - 1, y - 1, w + 2, h + 2), th.text)
            elif hov == name:
                draw_outline(img, (x - 1, y - 1, w + 2, h + 2), GRAY)
            draw_rect(img, rect, PAINT_COLORS[i])
        crect = PAINT_WIDGETS[4][1]
        draw_round_rect(img, crect, BLUE_HOVER if hov == "clear" else BLUE, th.bg)
        draw_text_centered(img, "CLR", crect, WHITE)
        draw_outline(img, (11, 21, 42, 42), GRAY)
        img[22:62, 12:52] = WHITE
        for cy in range(8):
            for cx in range(8):
                c = s.paint[cy, cx]
                if c:
                    img[22 + 5 * cy : 27 + 5 * cy, 12 + 5 * cx : 17 + 5 * cx] = PAINT_COLORS[c - 1]

    elif s.screen == SLIDER:
        draw_text_centered(img, str(s.slider), (0, 12, W, 12), th.text, scale=2)
        x0, tw = SLIDER_TRACK_X0, SLIDER_TRACK_W
        kx = x0 + round(s.slider * (tw - 1) / 10)
        img[30:33, x0 : x0 + tw] = GRAY
        img[30:33, x0 : kx + 1] = PURPLE
        knob = PURPLE if hov == "slide" else th.text
        draw_rect(img, (kx - 2, 27, 5, 9), knob)
        for i in range(10):
            draw_rect(img, (8 + 5 * i, 44, 4, 16), PURPLE if i < s.slider else th.bar)

    return img


def to_rgb(idx: np.ndarray) -> np.ndarray:
    return PALETTE[idx]


# --------------------------------------------------------------------------
# Génération de données
# --------------------------------------------------------------------------
def random_state(rng: np.random.Generator) -> State:
    """État aléatoire couvrant tout l'espace (pas seulement ce qu'atteint une marche aléatoire)."""
    s = State()
    s.screen = int(rng.integers(5))
    s.counter = int(rng.integers(100)) if rng.random() < 0.7 else int(rng.integers(5))
    s.toggles = [bool(b) for b in rng.random(3) < 0.5]
    density = rng.random() * 0.6 if rng.random() < 0.8 else 0.0
    mask = rng.random((8, 8)) < density
    s.paint = np.where(mask, rng.integers(1, 5, (8, 8)), 0).astype(np.uint8)
    s.paint_sel = int(rng.integers(4))
    s.slider = int(rng.integers(11))
    return s


def random_point_in(rng, rect):
    x, y, w, h = rect
    return int(x + rng.integers(w)), int(y + rng.integers(h))


def random_mouse(rng, s: State, prev=None):
    """Position souris : sur un widget, proche de la précédente, ou uniforme."""
    r = rng.random()
    if r < 0.45:
        _, rect = widgets(s)[rng.integers(len(widgets(s)))]
        return random_point_in(rng, rect)
    if r < 0.65 and prev is not None:
        mx = int(np.clip(prev[0] + rng.integers(-3, 4), 0, W - 1))
        my = int(np.clip(prev[1] + rng.integers(-3, 4), 0, H - 1))
        return mx, my
    return int(rng.integers(W)), int(rng.integers(H))


def sample_transition(rng: np.random.Generator, widget_click_p: float = 0.0):
    """Renvoie (frame, action=(mx, my, click), frame_suivante).

    widget_click_p : probabilité qu'un clic vise un widget (bouton, case...).
    Les clics utiles sont rares sinon (~1 % des exemples = un clic sur "+").
    """
    s = random_state(rng)
    pm = random_mouse(rng, s)
    cur = render(s, *pm)
    mx, my = random_mouse(rng, s, prev=pm)
    click = bool(rng.random() < 0.5)
    if click and rng.random() < widget_click_p:
        _, rect = widgets(s)[rng.integers(len(widgets(s)))]
        mx, my = random_point_in(rng, rect)
    s2 = step(s, mx, my, click)
    nxt = render(s2, mx, my)
    return cur, (mx, my, int(click)), nxt


def random_episode(rng: np.random.Generator, length: int, start: State | None = None):
    """Marche aléatoire réaliste depuis l'état initial : pour évaluer les rollouts."""
    s = start.copy() if start is not None else State()
    m = (32, 32)
    frames = [render(s, *m)]
    actions = []
    for _ in range(length):
        m = random_mouse(rng, s, prev=m)
        click = bool(rng.random() < 0.4)
        s = step(s, *m, click)
        actions.append((m[0], m[1], int(click)))
        frames.append(render(s, *m))
    return np.stack(frames), np.array(actions, dtype=np.int64)
