"""Le modèle neural qui remplace la couche applicative.

    logits(frame_suivante) = NeuralApp(frame_courante, action)

- Entrée : la frame courante en one-hot sur la palette (15 canaux), plus
  deux cartes spatiales pour l'action (position souris, clic) et deux
  canaux de coordonnées.
- L'action est aussi injectée globalement (embedding Fourier de x, y, clic)
  dans chaque bloc résiduel, comme le "timestep embedding" d'un modèle de
  diffusion. Utile pour les effets à distance (clic sur "+" -> le chiffre
  change en haut de l'écran).
- Sortie : une distribution sur les 15 couleurs pour chaque pixel. L'argmax
  donne une image parfaitement nette, ce qui limite la dérive quand le
  modèle tourne en boucle sur ses propres prédictions.

Architecture : patchify 2x2 (comme un ViT/DiT), puis U-Net 32 -> 16 -> 8 avec\nself-attention globale à 8x8, puis on re-déplie en 64x64 (pixel shuffle).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb_dim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(e)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = (t.transpose(-1, -2) for t in qkv.unbind(1))  # (b, heads, hw, d)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Stage(nn.Module):
    def __init__(self, cin, cout, emb_dim, n=2, attn=False):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResBlock(cin if i == 0 else cout, cout, emb_dim) for i in range(n)]
        )
        self.attn = nn.ModuleList([Attention(cout) for _ in range(n)]) if attn else None

    def forward(self, x, e):
        for i, blk in enumerate(self.blocks):
            x = blk(x, e)
            if self.attn is not None:
                x = self.attn[i](x)
        return x


class NeuralApp(nn.Module):
    def __init__(
        self, num_colors=15, size=64, patch=2, ch=(64, 128, 256), blocks=(2, 2, 2),
        mid_blocks=2, emb_dim=128, n_freq=8,
    ):
        super().__init__()
        self.num_colors, self.size, self.patch, self.n_freq = num_colors, size, patch, n_freq
        self.config = dict(
            num_colors=num_colors, size=size, patch=patch, ch=ch, blocks=blocks,
            mid_blocks=mid_blocks, emb_dim=emb_dim, n_freq=n_freq,
        )

        ys, xs = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None], persistent=False)

        self.act_mlp = nn.Sequential(
            nn.Linear(4 * n_freq + 1, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        L = len(ch)
        self.inp = nn.Conv2d((num_colors + 4) * patch * patch, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([Stage(ch[i], ch[i], emb_dim, n=blocks[i]) for i in range(L)])
        self.downs = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1) for i in range(L - 1)])
        self.mid = Stage(ch[-1], ch[-1], emb_dim, n=mid_blocks, attn=True)
        self.ups = nn.ModuleList([nn.Conv2d(ch[i + 1], ch[i], 3, padding=1) for i in range(L - 1)])
        self.dec = nn.ModuleList([Stage(2 * ch[i], ch[i], emb_dim, n=blocks[i]) for i in range(L)])
        self.out = nn.Sequential(
            nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], num_colors * patch * patch, 3, padding=1)
        )

    def action_embedding(self, act):
        xy = act[:, :2].float() / (self.size - 1)  # [0, 1]
        freqs = (2.0 ** torch.arange(self.n_freq, device=act.device)) * math.pi
        ang = xy[:, :, None] * freqs  # (b, 2, n_freq)
        feats = torch.cat([ang.sin().flatten(1), ang.cos().flatten(1), act[:, 2:3].float()], dim=1)
        return self.act_mlp(feats)

    def encode_input(self, frame, act):
        b = frame.shape[0]
        onehot = F.one_hot(frame.long(), self.num_colors).permute(0, 3, 1, 2).float()
        idx = (act[:, 1] * self.size + act[:, 0]).long()[:, None]
        mouse = torch.zeros(b, self.size * self.size, device=frame.device).scatter_(1, idx, 1.0)
        mouse = mouse.view(b, 1, self.size, self.size)
        click = mouse * act[:, 2].float()[:, None, None, None]
        return torch.cat([onehot, mouse, click, self.coords.expand(b, -1, -1, -1)], dim=1)

    def forward(self, frame, act):
        """frame: (b, H, W) indices de palette ; act: (b, 3) = (x, y, clic). -> logits (b, K, H, W)"""
        e = self.action_embedding(act)
        x = F.pixel_unshuffle(self.encode_input(frame, act), self.patch)
        x = self.inp(x)
        skips = []
        for i, stage in enumerate(self.enc):
            x = stage(x, e)
            skips.append(x)
            if i < len(self.downs):
                x = self.downs[i](x)
        x = self.mid(x, e)
        for i in reversed(range(len(self.dec))):
            if i < len(self.ups):
                x = self.ups[i](F.interpolate(x, scale_factor=2, mode="nearest"))
            x = self.dec[i](torch.cat([x, skips[i]], 1), e)
        return F.pixel_shuffle(self.out(x), self.patch)

    @torch.no_grad()
    def predict(self, frame, act):
        return self(frame, act).argmax(1).to(torch.uint8)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = NeuralApp(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
