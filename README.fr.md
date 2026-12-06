# NeuralApp : une app sans code, générée image par image par un réseau de neurones

*[English version](README.md)*

![Démo NeuralApp : réseau de neurones à gauche, vraie app à droite](docs/demo.gif)

**À gauche :** chaque image est générée par un réseau de neurones, à partir de l'image précédente et de la souris. Aucun code applicatif, aucun code de rendu.
**À droite :** la vraie app, codée à la main, qui reçoit les mêmes actions.
L'indicateur sous l'app neurale compare chaque image à la vraie : vert quand elle est identique au pixel près, rouge avec le nombre de pixels faux.

## L'idée

Et si on remplaçait la couche applicative par un modèle génératif ? Au lieu de coder une app, on entraîne un modèle qui, à chaque action de l'utilisateur, **génère directement l'écran suivant**. L'app devient une vidéo interactive.

C'est la même famille d'idées que les *world models* interactifs (GameNGen pour Doom, DIAMOND, Oasis, Genie), appliquée aux interfaces d'applications. Ce dépôt est un petit proof of concept qui s'entraîne en environ une heure sur un MacBook M2.

## Le principe

```
image_suivante = modèle(image, action)        action = (x, y, clic)
```

1. **Une vraie app jouet** ([src/neuralapp/app.py](src/neuralapp/app.py)) : pixel-art 64×64, un écran d'accueil et 4 mini-apps (un compteur de 0 à 99, des interrupteurs dont un **mode sombre** global, une grille de dessin 8×8, un slider). Survol, navigation, état persistant.
2. **Des données infinies** ([src/neuralapp/data.py](src/neuralapp/data.py)) : on tire un état aléatoire de l'app et une action souris aléatoire, on exécute la vraie app, on enregistre (image, action, image suivante). Rien n'est stocké sur disque.
3. **Le modèle** ([src/neuralapp/model.py](src/neuralapp/model.py)) : un U-Net de 11,5 M de paramètres qui travaille sur des blocs de 2×2 pixels. L'action est donnée à la fois spatialement (cartes souris et clic) et globalement (un embedding injecté dans chaque bloc, comme le timestep d'un modèle de diffusion). Il prédit, pour chaque pixel, une distribution sur les 15 couleurs de la palette.
4. **La démo** ([demo/](demo/)) : l'app neurale à côté de la vraie, et un tableau de bord d'entraînement en direct. L'app neurale tourne **en boucle fermée** : elle ne voit que ses propres images précédentes.

### Les choix qui font tenir le projet sur un portable

- **Basse résolution et pixels indexés sur une palette.** Chaque pixel est une classe parmi 15 couleurs, pas une valeur RVB. Les images (argmax) restent parfaitement nettes : une petite erreur ne devient pas du flou quand le modèle tourne sur ses propres prédictions.
- **Prédiction déterministe** (cross-entropie par pixel) plutôt que diffusion : l'app est déterministe, et ça s'entraîne beaucoup plus vite.
- **Les pixels qui changent pèsent plus** dans la loss (×6) : la plupart des pixels ne bougent pas d'une image à l'autre.
- **Un fine-tuning sur les clics utiles** : dans les données aléatoires, un clic sur « + » ne représente que ~1 % des exemples. Une seconde phase vise des boutons ou des cases dans 80 % des clics (`--widget-click-p 0.8`).

## Résultats

Checkpoint publié : 20 000 steps d'entraînement de base (48 min) + 7 000 steps de fine-tuning (18 min) sur un Apple M2.

| Mesure | Valeur |
|---|---|
| Images identiques à la vraie app au pixel près, 1 action plus loin | **90,7 %** |
| Pixels justes parmi ceux qui changent | 98,0 % |
| Images exactes sur 60 actions en boucle fermée | 66,9 % |
| Actions avant la première erreur en boucle fermée (moyenne) | 4,2 |

| Action (1 step, taux d'images parfaites) | |
|---|---|
| Mode sombre (tous les pixels changent), autres interrupteurs, slider, retour à l'accueil | 100 % |
| Compteur « + » / « − » | 97,7 % / 94,3 % |
| Coup de pinceau | 8,7 % (quelques pixels faux en bord de case) |
| **Ouvrir une app depuis l'accueil** | **0 %** (voir ci-dessous) |

![Courbes d'entraînement](docs/training_curves.png)

## Le vrai problème : la mémoire

![Le réseau a oublié la valeur du compteur](docs/memory.png)

Sur l'accueil, la valeur du compteur, le dessin, la position du slider et deux des interrupteurs **ne sont pas visibles**. Le modèle ne voit que l'image actuelle : quand on ouvre une mini-app, il ne peut que deviner ce qu'il y avait. C'est pour ça qu'ouvrir une app n'est jamais parfait, et que les rollouts en boucle fermée cassent après ~4 actions en moyenne.

Toute vraie app est pleine d'état invisible (autres onglets, données, historique). Les world models de jeux butent sur le même mur : ils « réinventent » le monde quand on se retourne. **Donner une mémoire au modèle est la prochaine étape.**

## Démarrage rapide

Nécessite [uv](https://docs.astral.sh/uv/) et Python ≥ 3.12. Tourne sur Apple Silicon (MPS), CUDA ou CPU (lent).

```bash
git clone https://github.com/arthurmaffre/neuralapp && cd neuralapp
uv sync
mkdir -p checkpoints
curl -L -o checkpoints/neuralapp.pt https://github.com/arthurmaffre/neuralapp/releases/download/v0.1/neuralapp.pt
uv run python demo/server.py        # puis http://localhost:8765
```

### L'entraîner soi-même

```bash
# 1. entraînement de base (~48 min sur M2)
uv run python scripts/train.py --steps 20000 --out checkpoints/neuralapp_base.pt

# 2. fine-tuning avec plus de clics sur les boutons (~18 min pour 7 000 steps)
uv run python scripts/train.py --init checkpoints/neuralapp_base.pt --widget-click-p 0.8 \
    --steps 7000 --lr 2e-4 --warmup 200 --out checkpoints/neuralapp.pt \
    --log runs_ft/train_log.csv --log-txt runs_ft/train.log
```

On peut ouvrir la démo pendant l'entraînement : elle recharge le checkpoint toute seule et trace les courbes en direct.

### Autres scripts

```bash
uv run python scripts/preview_app.py      # tous les écrans de la vraie app
uv run python scripts/rollout_gif.py      # GIF vraie app | app neurale sur des séquences aléatoires
uv run --group media python scripts/plot_training.py --lang fr
uv run --group media python scripts/make_x_video.py --lang fr --with-paint   # vidéo 1080p côte à côte (polices macOS)
```

## Feuille de route

1. **La mémoire** : un état latent que le modèle se transmet d'une image à l'autre, appris de bout en bout sur des séquences d'actions.
2. **Des apps plus riches** : clavier, scroll, listes, transitions animées.
3. **Plus de résolution** : un autoencodeur, le modèle travaillant dans l'espace latent, avec diffusion ou flow matching pour les contenus incertains.
4. **De vrais enregistrements** : entraîner sur de vraies sessions (écran + événements souris/clavier) de vraies apps.
5. **Zéro code** : conditionner le modèle par une description de l'app, pour générer des apps qui n'ont jamais été codées.

## Licence

[MIT](LICENSE)
