# Chess Reinforcement Learning (AlphaZero-Inspired)

Un projet complet d'Apprentissage par Renforcement (RL) et Supervisé pour entraîner de zéro un agent d'échecs inspiré de **AlphaZero** (Réseau de Neurones Résiduel + Recherche MCTS guidée par Policy et Value).

---

## 🚀 Fonctionnalités Clés

- **Agent MCTS AlphaZero** : recherche arborescente guidée par les prédictions du réseau (`Policy` et `Value`) via la formule PUCT, bruit de Dirichlet à la racine en self-play.
- **MCTS par lots avec virtual loss & cache de transposition** : plusieurs feuilles *différentes* évaluées en un seul appel réseau (cache vidé à chaque coup).
- **Ouvertures aléatoires** : chaque partie de self-play commence par 2 à 4 coups légaux aléatoires (non stockés dans le buffer).
- **Température** : en self-play, coup tiré proportionnellement aux visites pendant les 30 premiers coups MCTS, puis coup le plus visité.
- **Réseau** : ResNet de 8 blocs résiduels × 128 canaux, tête Policy (4288 logits) et tête Value (`tanh`, dans [-1, 1]).
- **Auto-apprentissage & supervisé** : self-play (`train.py`) et pré-entraînement sur PGN (`train_supervised.py`), avec des checkpoints interchangeables.
- **Évaluation** : matchs contre un joueur aléatoire ou un autre modèle (`evaluate.py`).
- **Interfaces graphiques** : humain contre IA (`play_agent.py` / `play.py`) et humain contre humain (`python -m tools.play_gui`).

---

## 📁 Structure & Guide des Fichiers

```text
chess_RL/
├── agent/
│   ├── base_agent.py          # Base commune (réseau, save/load) + Random, Greedy, ε-Greedy, UCB (heuristique)
│   └── mcts_agent.py          # MCTS PUCT par lots (virtual loss, cache de transposition)
├── environment/
│   ├── chess_env.py           # Environnement (règles, fins de partie, récompenses)
│   └── board_encoder.py       # Tenseur (17, 8, 8), espace d'actions (4288), NUM_PLANES / NUM_ACTIONS
├── models/
│   └── network.py             # ResNet ChessNet + save_weights / load_weights
├── training/
│   ├── trainer.py             # Self-play et pas de gradient
│   ├── losses.py              # Pertes Policy/Value partagées (RL et supervisé)
│   └── replay_buffer.py       # Replay buffer compact (pi creux, états float16)
├── tools/
│   ├── board_view.py          # Échiquier Tkinter commun (dessin, clics, choix de promotion)
│   └── play_gui.py            # Humain contre humain
├── tests/                     # Tests pytest
├── assets/pieces/             # Images PNG des pièces
├── data/                      # Fichiers PGN pour le supervisé (ex : data/games.pgn, non versionné)
├── saved_models/              # Poids (.pt) et checkpoints complets (.ckpt), non versionnés
├── logs/                      # Journaux CSV d'entraînement, non versionnés
├── train.py                   # Entraînement RL (self-play)
├── train_supervised.py        # Pré-entraînement supervisé à partir de PGN
├── evaluate.py                # Matchs d'évaluation
├── play_agent.py              # Humain contre IA
├── play.py                    # Alias de play_agent.py
├── pytest.ini
└── requirements.txt
```

### 🧩 Conventions importantes

- **Encodage de l'état** (`board_to_tensor`, 17 plans) : 12 plans de pièces, trait, roques, case en passant, compteur des 50 coups, répétition.
- **Espace d'actions** (4288) : `from*64 + to` pour les coups normaux et les promotions en dame ; 144 indices dédiés aux sous-promotions (couleur × colonne × direction × pièce).
- **Valeur** : la sortie Value du réseau et la cible `z` sont exprimées du point de vue du **joueur au trait**.
- **MCTS** : `node.value_sum` est exprimé du point de vue du joueur **qui a joué `node.move`**.
- **Récompenses de `ChessEnvironment.step`** : du point de vue du joueur **qui vient de jouer** (+1 pour un mat, 0 pour une nulle ; avec `use_material_rewards`, petits bonus de capture et -0.001 par coup). La triple répétition *effective* et la règle des 50 coups terminent la partie (`get_outcome` dans `environment/chess_env.py`).
- **Ces récompenses intermédiaires ne servent pas à l'apprentissage** : le réseau n'apprend que de la cible `z` calculée en fin de partie (voir `--use_material_rewards` ci-dessous).

> ⚠️ Les modèles entraînés avant ces corrections (encodage à 14 plans) ne sont plus compatibles : `load` lève une erreur explicite (et `train.py --resume` / `play_agent.py` s'arrêtent). Il faut réentraîner ou supprimer ces fichiers.

---

## 🛠️ Installation

```bash
cd chess_RL
python -m venv venv
source venv/bin/activate  # Sur Windows : venv\Scripts\activate
pip install -r requirements.txt
```

Les interfaces graphiques utilisent **Tkinter**, qui ne s'installe pas avec `pip` : sous Debian/Ubuntu (y compris WSL), `sudo apt install python3-tk`. Sous WSL, l'affichage nécessite WSLg (Windows 11).

---

## 🔄 Workflow

```mermaid
flowchart LR
    PGN[(data/games.pgn)] -->|train_supervised.py<br/>optionnel| PT[saved_models/chess_agent.pt]
    PT -->|train.py --resume| SP[Self-play MCTS]
    SP -->|positions s, pi, z| RB[(Replay buffer)]
    RB -->|mini-lots| GD[Descente de gradient]
    GD -->|nouveaux poids| SP
    GD -->|toutes les N parties| PT
    PT --> EV[evaluate.py]
    PT --> PLAY[play_agent.py]
```

---

## 🏋️‍♂️ Entraînement

### Entraînement RL (self-play)
```bash
python train.py --num_games 100 --num_simulations 50 --batch_size 256 --eval_every 20
```
*Options clés* (défauts entre parenthèses) : `--num_games` (20), `--num_simulations` (30), `--mcts_batch_size` (8), `--batch_size` (256), `--train_steps_per_game`, `--max_steps` (250), `--buffer_capacity` (100 000), `--lr` (1e-3), `--save_path`, `--use_material_rewards`, `--resume`, `--checkpoint_every` (10), `--eval_every` (0 = jamais), `--eval_games` (4), `--seed`, `--compile`.

- Après chaque partie, l'entraînement ne commence que lorsque le buffer contient au moins `--batch_size` positions. Le nombre de pas de gradient vaut `--train_steps_per_game`, ou par défaut `max(1, 2 × positions_ajoutées // batch_size)`.
- `--max_steps` compte les coups MCTS (hors ouverture aléatoire) ; une partie qui l'atteint est notée `max_steps` et traitée comme une nulle pour la cible `z`.
- Les poids sont écrits dans `--save_path` (`saved_models/chess_agent.pt` par défaut) toutes les `--checkpoint_every` parties et à la fin. Un checkpoint complet (poids, optimiseur, numéro de partie) est écrit à côté, en `.ckpt`.
- `--resume` charge le `.ckpt` s'il existe, **sinon** le `.pt`. Sans `--resume`, l'entraînement repart de zéro et écrase les fichiers existants.
- Le replay buffer n'est pas sauvegardé : il repart vide à chaque lancement.
- Un journal CSV (une ligne par partie) est écrit dans `logs/`.
- `--use_material_rewards` : pour les parties coupées par `--max_steps` (issue inconnue), la cible vaut `z = tanh(0.2 × différence de matériel en pions)` au lieu de 0. Une nulle réellement survenue vaut toujours 0. Dans nos essais courts, ce flag n'a pas amélioré les résultats (plus de nulles par répétition qu'avec la valeur par défaut) : à réserver à l'expérimentation.

### Pré-entraînement supervisé
```bash
python train_supervised.py --pgn_path data/games.pgn --epochs 3 --batch_size 256
```
*Options* : `--pgn_path`, `--save_path`, `--epochs`, `--lr`, `--batch_size`, `--shuffle_buffer` (50 000), `--max_games`, `--val_fraction` (0.02), `--max_val_positions`, `--fresh`, `--seed`.

- Les positions sont mélangées par blocs (`--shuffle_buffer`), une partie des parties sert à la validation (`--val_fraction`, avec perte et précision top-1 affichées), et seules les parties terminées (`1-0`, `0-1`, `1/2-1/2`) sont utilisées.
- Cible : `pi` = le coup réellement joué (one-hot), `z` = le résultat de la partie vu du joueur au trait.
- Si `--save_path` existe déjà, ses poids sont repris (sauf avec `--fresh`) ; le fichier est **écrasé** à la fin de chaque époque.
- Seul le `.pt` est écrit. Pour enchaîner sur le self-play avec `train.py --resume`, supprimez d'abord un éventuel `.ckpt` du même nom, sinon c'est l'ancien checkpoint RL qui sera repris.

### Évaluation
```bash
python evaluate.py --model_a saved_models/chess_agent.pt --opponent random --games 10
python evaluate.py --model_a nouveau.pt --opponent model --model_b ancien.pt --games 20
```
Les couleurs alternent à chaque partie ; les agents MCTS jouent de façon déterministe (température 0, sans bruit). Le score vaut `(victoires + 0.5 × nulles) / parties`. Autres options : `--num_simulations` (30), `--max_plies` (300, au-delà : nulle), `--seed`, `--compile`.

---

## 🎮 Jouer

```bash
python play_agent.py --strategy mcts --num_simulations 100 --color white
python play.py                 # alias de play_agent.py
python -m tools.play_gui       # humain contre humain
```
*Options de `play_agent.py`* : `--model_path` (`saved_models/chess_agent.pt`), `--strategy` (`mcts`, `greedy`, `epsilon`, `ucb`, `random`), `--num_simulations` (100), `--color` (`white` / `black`), `--compile`. Seule la stratégie `mcts` utilise la recherche ; `greedy`, `epsilon` et `ucb` jouent directement à partir de la Policy du réseau.

---

## 🧪 Tests Unitaires

```bash
python -m pytest
```
