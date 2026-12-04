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
│   └── mcts_agent.py          # Agent MCTS (s'appuie sur engine/mcts.py)
├── engine/                    # Moteur de jeu rapide (sans torch côté workers)
│   ├── mcts.py                # Recherche PUCT par lots, en générateur reprenable (arbre en tableaux numpy)
│   ├── games.py               # Parties de self-play et de match (écrites une seule fois, en générateurs)
│   ├── parallel.py            # ParallelRunner (serveur GPU + workers CPU) / SequentialRunner
│   ├── worker.py              # Processus worker : fait avancer des dizaines de parties à la fois
│   ├── gpu.py                 # Inférence rapide : BatchNorm fusionnées, fp16, CUDA Graphs
│   ├── packing.py             # Format compact des demandes d'évaluation
│   ├── resign.py              # Calibration du seuil d'abandon
│   ├── progress.py            # Barre de progression
│   └── uci.py                 # Adversaire UCI (Stockfish) pour evaluate_elo.py
├── environment/
│   ├── chess_env.py           # Environnement (règles, fins de partie, récompenses)
│   └── board_encoder.py       # Tenseur (17, 8, 8), espace d'actions (4288), NUM_PLANES / NUM_ACTIONS
├── models/
│   └── network.py             # ResNet ChessNet + save_weights / load_weights
├── training/
│   ├── trainer.py             # Self-play et pas de gradient
│   ├── losses.py              # Pertes Policy/Value partagées (RL et supervisé)
│   ├── shards.py              # Format des shards de positions (supervisé à grande échelle)
│   └── replay_buffer.py       # Replay buffer compact (pi creux, états float16)
├── tools/
│   ├── board_view.py          # Échiquier Tkinter commun (dessin, clics, choix de promotion)
│   ├── bench_selfplay.py      # Benchmark du self-play (séquentiel / parallèle)
│   ├── prepare_supervised.py  # PGN / zip de PGN -> shards pour train_supervised.py --data_dir
│   └── play_gui.py            # Humain contre humain
├── tests/                     # Tests pytest
├── assets/pieces/             # Images PNG des pièces
├── data/                      # Fichiers PGN pour le supervisé (ex : data/games.pgn, non versionné)
├── saved_models/              # Poids (.pt) et checkpoints complets (.ckpt), non versionnés
├── logs/                      # Journaux CSV d'entraînement, non versionnés
├── train.py                   # Entraînement RL (self-play)
├── train_supervised.py        # Pré-entraînement supervisé (PGN, ou shards avec --data_dir)
├── evaluate.py                # Matchs d'évaluation
├── evaluate_elo.py            # Estimation de l'Elo contre Stockfish bridé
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
    PT -->|train.py --init_from| SP[Self-play MCTS]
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
L'apprentissage est **purement par renforcement** : les seules données d'entraînement sont les parties de self-play (cibles π = visites du MCTS, z = résultat). Le modèle supervisé ne sert, au besoin, que de poids de départ.
```bash
# Depuis zéro (comme AlphaZero) : petit réseau 64 x 6, 100 simulations
python train.py --preset scratch --save_path saved_models/scratch.pt
# Affiner le modèle supervisé, avec gating
python train.py --preset finetune --init_from saved_models/supervised.pt --save_path saved_models/rl.pt
# Essai rapide d'une idée (quelques minutes), combinable avec --init_from
python train.py --preset quick --save_path saved_models/essai.pt
```
Un préréglage (`--preset`) ne fait que changer des valeurs par défaut : toute option donnée explicitement l'emporte.

| Préréglage | Réseau | Simulations | Parties / itération | Total | Autres |
|---|---|---|---|---|---|
| `scratch` | 64 × 6 | 100 | 256 | 20 000 | lr 1e-3, évaluation contre aléatoire et départ |
| `finetune` | celui de `--init_from` | 200 | 128 | 5 000 | gating, `--init_from` ou `--resume` requis |
| `quick` | 128 × 8 (ou `--blocks/--channels`) | 50 | 64 | 256 | gating chaque itération sur 20 parties, éval toutes les 2 |

*Options clés* (défauts entre parenthèses) :
- volume : `--num_games` (20), `--games_per_iteration` (25), `--train_steps_per_iteration`, `--value_only_iterations` (0), `--batch_size` (256), `--buffer_capacity` (100 000), `--lr` (1e-4 avec `--init_from`, sinon 1e-3) ;
- recherche : `--num_simulations` (30), `--mcts_batch_size` (8), `--max_steps` (250), `--reuse_tree` (non), `--resign` (oui), `--resign_threshold` (-0.9), `--resign_control` (0.1), `--use_material_rewards` ;
- moteur : `--workers` (min(8, CPU − 2) ; 0 = séquentiel), `--parallel_games` (128), `--fp16` (oui ; `--no-fp16` pour l'inférence fp32 exacte) ;
- réseau (départ de zéro) : `--blocks` (8), `--channels` (128). Au chargement (`--init_from`, `--resume`, `evaluate.py`, `play_agent.py`), l'architecture est lue dans les poids ;
- évaluation et gating : `--eval_every` (4 itérations ; 0 = jamais), `--eval_games` (20), `--eval_opponent` (`reference`), `--eval_reference`, `--eval_opening_plies` (4), `--eval_simulations` (= `--num_simulations`), `--gating`, `--gate_games` (30), `--gate_threshold` (0.6), `--gate_every` (2) ;
- fichiers : `--save_path`, `--resume`, `--init_from`, `--seed`, `--compile`.

#### Moteur rapide
- **Parallélisme** : le processus principal sert de serveur GPU ; `--workers` processus CPU font avancer `--parallel_games` parties en même temps et envoient leurs positions à évaluer. Le serveur les regroupe en un seul gros lot par réseau (des centaines de positions au lieu de 8). Chaque partie suit exactement la même logique qu'en séquentiel (tests d'identité au bit près dans `tests/test_engine.py`).
- **Inférence** (`--fp16`) : BatchNorm fusionnées dans les convolutions, poids fp16, CUDA Graphs. L'entraînement reste en fp32.
- **Réutilisation de l'arbre** (`--reuse_tree`) : après chaque coup, le sous-arbre du coup joué devient la racine ; ses visites comptent dans `--num_simulations`, et le bruit de Dirichlet est ré-appliqué. Mesure (supervisé, 60 parties) : environ 26 % d'évaluations réseau en moins, mais à `--num_simulations` égal le joueur est un peu plus faible (score 0.40 contre un arbre neuf) ; à coût égal (135 simulations avec réutilisation contre 100 sans), il fait jeu égal (0.525). C'est donc un réglage vitesse/qualité, pas un gain gratuit : **désactivée par défaut** (comportement d'origine), `--reuse_tree` pour l'activer.
- **Abandon calibré** (`--resign`) : un camp abandonne si la valeur de la racine reste sous le seuil pendant 3 de ses coups consécutifs ; la cible z vaut alors ±1, comme un mat. Le seuil est choisi automatiquement (le plus agressif ≤ `--resign_threshold` donnant ≤ 5 % de faux abandons) à partir des parties jouées sans abandon : toutes tant que la calibration n'est pas fiable (≥ 50 parties, ≥ 20 abandons potentiels), puis `--resign_control` = 10 % des parties. La calibration est conservée dans le `.ckpt`. Colonnes CSV : `resign_threshold`, `false_resign_rate`.
- `--games_per_iteration` doit être au moins égal à `--parallel_games` pour occuper le GPU (sinon la fin de chaque itération tourne avec peu de parties).
- **Progression** : pendant le self-play et chaque match, une barre indique les parties terminées, le nombre d'évaluations du réseau (qui augmente en continu : les premières parties ne finissent qu'au bout de plusieurs minutes) et, pour le self-play, l'avancement du run et sa fin estimée. Dans un terminal, la ligne se met à jour sur place ; quand la sortie est redirigée (`| tee`, fichier), une ligne est écrite toutes les 30 s.

| Mesure (RTX 2050, i5-12450H, réseau 128 × 8) | Avant | Maintenant |
|---|---|---|
| Self-play, 200 simulations | ~131 parties/h | ~1 200 parties/h (×9) |
| Self-play, 100 simulations + réutilisation d'arbre | — | ~3 100 parties/h |
| Itération `quick` depuis zéro (64 × 6, 50 simulations, 64 parties) | — | ~30 s (~7 500 parties/h) |

- **Entraînement par itérations** : chaque itération joue `--games_per_iteration` parties avec des poids figés, puis fait `--train_steps_per_iteration` pas de gradient (par défaut `max(1, 2 × positions_de_l'itération // batch_size)`), sur le buffer conservé d'une itération à l'autre. Viennent ensuite le gating (si activé), l'évaluation et la sauvegarde.
- `--value_only_iterations N` : pendant les N premières itérations du lancement **qui entraînent réellement** (une itération dont le buffer est encore trop petit ne compte pas), seule la perte de valeur est rétropropagée. La tête policy est figée, mais le tronc commun apprend : les sorties de la policy peuvent donc légèrement bouger.
- Sans `--lr`, le taux vaut 1e-4 avec `--init_from` (affiner un modèle existant) et 1e-3 sinon. Avec `--resume`, c'est celui de l'optimiseur sauvegardé. Le lr utilisé est affiché au démarrage.
- `--max_steps` compte les coups MCTS (hors ouverture aléatoire) ; une partie qui l'atteint est notée `max_steps` et traitée comme une nulle pour la cible `z`.
- Les poids sont écrits dans `--save_path` (`saved_models/chess_agent.pt` par défaut) à la fin de chaque itération. Un checkpoint complet (poids, optimiseur, numéro de partie) est écrit à côté, en `.ckpt`.
- `--resume` charge le `.ckpt` s'il existe, **sinon** le `.pt`. Sans `--resume`, l'entraînement repart de zéro et écrase les fichiers existants.
- `--init_from FICHIER` démarre depuis d'autres poids (typiquement le modèle supervisé), avec un optimiseur neuf, **sans modifier ce fichier** : les résultats vont dans `--save_path`. Incompatible avec `--resume`.
- **Évaluation** (`--eval_every N`) : toutes les N itérations, `--eval_games` parties (jouées en parallèle, à `--eval_simulations`) contre chaque adversaire choisi par `--eval_opponent`. Avec `--gating`, c'est **`rl_best`** (le modèle qui compte) qui est évalué, sinon le candidat ; tant que `rl_best` est identique au modèle de départ, le match contre lui (score 0.5 garanti) n'est pas joué :
  - `random` : un joueur aléatoire ;
  - `reference` : le modèle de référence, c'est-à-dire par défaut le **modèle de départ du premier lancement** (le modèle supervisé avec `--init_from`), conservé dans le `.ckpt` et donc identique après chaque `--resume` ; ou le fichier donné par `--eval_reference` ;
  - `both` : les deux. Défaut : `reference`.

  Un score > 0.5 contre la référence signifie que le RL a amélioré le modèle. Les scores sont aussi écrits dans le journal CSV (`eval_random_score`, `eval_reference_score`).
- **Gating** (`--gating`, comme AlphaGo Zero) : le self-play est joué par le **meilleur modèle validé**, pas par le modèle en cours d'entraînement. Toutes les `--gate_every` itérations d'entraînement, le candidat affronte ce meilleur modèle sur `--gate_games` parties. S'il atteint `--gate_threshold`, il doit encore faire au moins 0.5 contre le **modèle de départ** (l'ancre, conservée dans le `.ckpt` au fil des reprises) sur `--gate_games` parties. Seulement alors il devient le meilleur, et ses poids sont écrits dans `<save_path>_best.pt` (par exemple `saved_models/rl_best.pt`). Ce fichier est écrit dès le début du run (avec le modèle de départ), puis à chaque promotion : c'est lui qu'il faut utiliser pour jouer ou évaluer.
  - Pourquoi 30 parties et 0.6 ? Avec 20 parties et 0.55, un candidat de même force était promu environ une fois sur trois, et un candidat plus faible (score réel 0.45) encore environ une fois sur six : les promotions chanceuses s'accumulaient. Avec 30 parties et 0.6, ces taux tombent à environ 12 % et 3 %, et le contrôle contre l'ancre empêche de dériver sous le modèle de départ. Le risque n'est pas nul pour autant : c'est un test statistique.
  - Coût : `--gate_games` parties toutes les `--gate_every` itérations, et autant en plus quand le seuil est atteint. Colonnes CSV : `gate_score`, `anchor_score`, `promoted`.
- Le replay buffer n'est pas sauvegardé : il repart vide à chaque lancement.
- Un journal CSV (une ligne par partie) est écrit dans `logs/`. Les informations d'itération (`train_steps`, `value_only`, pertes, scores, `resign_threshold`, `false_resign_rate`) sont sur la dernière ligne de chaque itération. Les parties d'une itération étant jouées en parallèle, la colonne `seconds` est la durée moyenne par partie de la phase de self-play.
- `--use_material_rewards` : pour les parties coupées par `--max_steps` (issue inconnue), la cible vaut `z = tanh(0.2 × différence de matériel en pions)` au lieu de 0. Une nulle réellement survenue vaut toujours 0. Dans nos essais courts, ce flag n'a pas amélioré les résultats (plus de nulles par répétition qu'avec la valeur par défaut) : à réserver à l'expérimentation.

### Pré-entraînement supervisé
```bash
python train_supervised.py --pgn_path data/games.pgn --epochs 3 --batch_size 256
```
*Options* : `--pgn_path`, `--save_path`, `--epochs`, `--lr`, `--batch_size`, `--shuffle_buffer` (50 000), `--max_games`, `--val_fraction` (0.02), `--max_val_positions`, `--fresh`, `--seed`.

- Les positions sont mélangées par blocs (`--shuffle_buffer`), une partie des parties sert à la validation (`--val_fraction`, avec perte et précision top-1 affichées), et seules les parties terminées (`1-0`, `0-1`, `1/2-1/2`) sont utilisées.
- Cible : `pi` = le coup réellement joué (one-hot), `z` = le résultat de la partie vu du joueur au trait.
- Si `--save_path` existe déjà, ses poids sont repris (sauf avec `--fresh`) ; le fichier est **écrasé** à la fin de chaque époque.
- Seul le `.pt` est écrit. Pour enchaîner sur le self-play, utilisez `--init_from`, qui suivra les progrès par rapport au modèle supervisé :
  ```bash
  python train_supervised.py --save_path saved_models/supervised.pt
  python train.py --preset finetune --init_from saved_models/supervised.pt --save_path saved_models/rl.pt
  ```
- **Pourquoi ces réglages ?** Lancé avec un lr de 1e-3, en entraînant la policy dès les deux premières parties, le RL dégrade le modèle supervisé (score d'environ 0.15 contre lui sur un run de 950 parties). La policy apprend par cœur les quelques parties disponibles et perd ce qu'elle avait appris des parties humaines. Le modèle dégradé produit ensuite lui-même ses données. Le lr de 1e-4 et le gating (avec contrôle contre l'ancre) évitent cette spirale. La phase « valeur seule » reste disponible (`--value_only_iterations`), mais elle n'a pas aidé dans le run du 27/11 (score d'environ 0.30 contre le supervisé) : le préréglage `finetune` ne l'utilise pas. Une amélioration réelle par rapport au supervisé demande en revanche beaucoup de parties (des milliers).

### Supervisé à grande échelle (Lichess Elite Database)
Pour des centaines de milliers de parties, le mode PGN ci-dessus est trop lent : il relit et réencode tout le PGN à chaque époque, dans un seul processus. On convertit donc les parties **une fois** en shards binaires, puis on entraîne à partir d'eux.

1. Télécharger des mois de la [Lichess Elite Database](https://database.nikonoel.fr/) dans `data/` : ce sont des fichiers `lichess_elite_AAAA-MM.zip`, qu'il est inutile de décompresser.
2. Préparer les shards, sur plusieurs cœurs. Pour 3 mois, soit environ 850 000 parties et 77 M positions, il faut environ 10 Go et une demi-heure :
   ```bash
   python -m tools.prepare_supervised data/lichess_elite_*.zip --out data/shards/elite
   ```
   - Toutes les parties terminées sont gardées, sans filtre de niveau.
   - Une partie sur 50 va en validation (`--val_every`).
   - `meta.json` récapitule les parties et positions gardées et rejetées.
   - *Options* : `--workers`, `--shard_size` (1 M positions), `--val_every` (50), `--max_games` (pour un essai), `--overwrite`.
3. Entraîner un **nouveau** modèle :
   ```bash
   python train_supervised.py --data_dir data/shards/elite --save_path saved_models/supervised_elite.pt 2>&1 | tee logs/supervised_elite_console.txt
   ```
   - Le réseau fait 8 blocs × 128 canaux (`--blocks`, `--channels`), le même format que le RL. Il part de zéro, ou de `--init_from`.
   - Lots de 1024, 2 époques, lr maximal de 1e-3 avec montée sur `--warmup_steps` (1000) puis décroissance cosinus.
   - Précision mixte fp16 sur GPU (`--no-fp16` pour la désactiver). Les positions sont décodées sur le GPU.
   - Seuls `--mix_shards` shards (4) sont en RAM à la fois. Leurs positions sont mélangées entre elles, et l'ordre est déterministe pour une graine donnée.
   - **Toutes les `--save_every_minutes` (20)** : validation (pertes et précision top-1), puis écriture du `.pt`, du `.ckpt` (poids, optimiseur, position dans les données) et d'une ligne du CSV `logs/supervised_*.csv`.
   - **Arrêt et reprise** : Ctrl+C sauvegarde avant de quitter. On reprend exactement au même endroit avec :
     ```bash
     python train_supervised.py --data_dir data/shards/elite --save_path saved_models/supervised_elite.pt --resume
     ```
     Sans `--resume`, un `--save_path` existant est refusé : un modèle existant n'est jamais écrasé. `--resume` sans `.ckpt` est une erreur.
   - Le GPU doit être libre : ne pas lancer cet entraînement en même temps qu'un run RL.
4. Mesurer le résultat, puis affiner par RL :
   ```bash
   python evaluate.py --model_a saved_models/supervised_elite.pt --opponent model --model_b saved_models/supervised.pt --games 200 --num_simulations 200
   python evaluate_elo.py --model saved_models/supervised_elite.pt --levels 1320,1500,1700
   python train.py --preset finetune --init_from saved_models/supervised_elite.pt --save_path saved_models/rl_elite.pt
   ```

### Évaluation
```bash
python evaluate.py --model_a saved_models/chess_agent.pt --opponent random --games 10
python evaluate.py --model_a nouveau.pt --opponent model --model_b ancien.pt --games 20
```
Les parties se jouent par paires : chaque paire part d'une même ouverture aléatoire de `--opening_plies` demi-coups (4 par défaut), A ayant les Blancs puis les Noirs. Sans cela, deux agents MCTS déterministes (température 0, sans bruit) rejoueraient toujours les deux mêmes parties. Le score vaut `(victoires + 0.5 × nulles) / parties`. Autres options : `--num_simulations` (30), `--max_plies` (300, au-delà : nulle), `--seed`, `--compile`, `--workers` (parties jouées en parallèle ; 0 = séquentiel), `--parallel_games` (64), `--fp16`/`--no-fp16`, `--reuse_tree` (désactivé par défaut).


### Estimer l'Elo
`evaluate_elo.py` fait jouer le modèle contre **Stockfish bridé** (`UCI_LimitStrength` + `UCI_Elo`) à plusieurs niveaux, puis retient l'Elo qui explique le mieux l'ensemble des résultats (maximum de vraisemblance), avec sa marge à 95 %.

1. Installer un Stockfish récent (le paquet d'Ubuntu 20.04, Stockfish 11, est trop ancien) : télécharger `stockfish-ubuntu-x86-64-avx2.tar` sur [stockfishchess.org/download](https://stockfishchess.org/download/), puis `tar -xf stockfish-ubuntu-x86-64-avx2.tar -C ~`.
2. Lancer :
   ```bash
   python evaluate_elo.py --model saved_models/rl_sup_best.pt --stockfish ~/stockfish/stockfish-ubuntu-x86-64-avx2
   ```
*Options* : `--levels` (`1400,1800,2200`), `--games` par niveau (60), `--num_simulations` du bot (200), `--movetime` de Stockfish (0.1 s), `--opening_plies` (4), `--max_plies` (300), `--workers`, `--parallel_games` (64), `--fp16`/`--no-fp16`, `--seed`, `--csv` (`logs/elo_results.csv`).

- Les parties se jouent par paires d'ouvertures (couleurs inversées), toutes en parallèle ; chaque worker pilote ses propres processus Stockfish (1 thread chacun).
- Le résultat affiche, par niveau, V / N / D, le score et l'Elo qu'il implique, puis l'Elo global : par exemple `Elo estimé : 1640 ± 55 (95 %)`. Il est ajouté à `logs/elo_results.csv` pour suivre les modèles dans le temps.
- Précision : environ ±70 Elo pour 100 parties autour d'un score de 0.5, ±35 pour 400. Les niveaux les plus utiles sont ceux où le bot marque entre 0.2 et 0.8 ; si tous les scores sont extrêmes, le script propose d'autres niveaux.
- Limites : l'échelle `UCI_Elo` est un classement entre moteurs (à ±100 près), pas un Elo Lichess ou FIDE. Le résultat dépend de `--num_simulations` et de `--movetime`. Il est surtout fiable pour **comparer des modèles avec les mêmes réglages**. Ne pas le lancer pendant un entraînement (les deux se ralentissent).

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
