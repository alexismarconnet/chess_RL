# Chess Reinforcement Learning (AlphaZero-Inspired)

Un projet complet d'Apprentissage par Renforcement (RL) et Supervisé pour entraîner de zéro un agent d'échecs inspiré de **AlphaZero** (Réseau de Neurones Résiduel + Recherche MCTS guidée par Policy et Value).

---

## 🚀 Fonctionnalités Clés

- **Agent MCTS AlphaZero** : recherche arborescente guidée par les prédictions du réseau (`Policy` et `Value`) via la formule PUCT (coefficient d'exploration croissant avec les visites), FPU réduite pour les coups non explorés, double répétition comptée nulle dans l'arbre, bruit de Dirichlet à la racine en self-play.
- **MCTS par lots avec virtual loss & cache de transposition** : plusieurs feuilles *différentes* évaluées en un seul appel réseau (cache vidé à chaque coup).
- **Ouvertures aléatoires** : chaque partie de self-play commence par 2 ou 4 demi-coups légaux aléatoires (toujours un nombre pair, pour que les Blancs gardent le trait ; non stockés dans le buffer).
- **Self-play à la KataGo** : seuls 25 % des coups (recherche complète) servent de cibles, les autres sont joués avec une recherche 4 fois plus courte ; les visites dues seulement à l'exploration sont retirées des cibles.
- **Gating par SPRT** : un candidat n'est promu que si un test séquentiel conclut qu'il est meilleur (±25 Elo, risques de 10 %).
- **Température** : en self-play, coup tiré proportionnellement aux visites pendant les 30 premiers coups MCTS, puis coup le plus visité.
- **Réseau** : ResNet de 8 blocs résiduels × 128 canaux (2,8 M de paramètres), tête Policy convolutive (8 × 8 × 73 = 4 672 logits) et tête Value (`tanh`, dans [-1, 1]).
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
│   ├── stats.py               # Elo (score, marge à 95 %, maximum de vraisemblance) et SPRT du gating
│   └── uci.py                 # Adversaire UCI (Stockfish) pour evaluate_elo.py
├── environment/
│   ├── chess_env.py           # Environnement (règles, fins de partie, récompenses)
│   └── board_encoder.py       # Tenseur (22, 8, 8) vu du joueur au trait, coups 8x8x73 (4672), NUM_PLANES / NUM_ACTIONS
├── models/
│   └── network.py             # ResNet ChessNet + save_weights / load_weights / param_groups
├── training/
│   ├── trainer.py             # Self-play et pas de gradient
│   ├── losses.py              # Pertes Policy/Value partagées (RL et supervisé)
│   ├── shards.py              # Format des shards de positions (supervisé à grande échelle)
│   └── replay_buffer.py       # Replay buffer circulaire compact (positions compactes, pi creuse), sauvegardé dans le .ckpt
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

- **Encodage de l'état, version 2** (`board_to_tensor`, 22 plans, `ENCODING_VERSION = 2`). Le plateau est vu **du joueur au trait** : quand les Noirs jouent, il est retourné verticalement et les couleurs sont échangées. Une position et son miroir couleurs inversées donnent donc le même tenseur, au plan couleur près. Les plans sont :
  - 0 à 5 : mes pièces ; 6 à 11 : les pièces adverses ;
  - 12 : couleur (1 si je joue les Noirs) ;
  - 13 à 16 : mes petit et grand roques, puis ceux de l'adversaire ;
  - 17 : case de prise en passant ; 18 : compteur des 50 coups / 100 ;
  - 19 et 20 : position déjà vue au moins 1 fois, au moins 2 fois ;
  - 21 : plan de 1 (repère des bords pour les convolutions).
- **Format compact** (17 entiers, `encode_position`) : 12 bitboards absolus, trait, masque de roque sur 4 bits, case en passant, compteur des 50 coups, nombre de répétitions. Il sert au buffer, aux shards et aux échanges avec les workers ; `decode_compact` (numpy) et `decode_compact_torch` (GPU) le transforment en tenseur, de façon identique (testé).
- **Espace d'actions** (8 × 8 × 73 = 4 672, comme AlphaZero), relatif au joueur au trait : `move_to_action(move, turn)` = `plan × 64 + case de départ` (vue du joueur au trait). Plans 0 à 55 : 8 directions × 7 distances (la promotion en dame en fait partie) ; 56 à 63 : sauts de cavalier ; 64 à 72 : 3 directions × 3 sous-promotions.
- **Valeur** : la sortie Value du réseau et la cible `z` sont exprimées du point de vue du **joueur au trait**.
- **MCTS** : `node.value_sum` est exprimé du point de vue du joueur **qui a joué `node.move`**.
- **Récompenses de `ChessEnvironment.step`** : du point de vue du joueur **qui vient de jouer** (+1 pour un mat, 0 pour une nulle ; avec `use_material_rewards`, petits bonus de capture et -0.001 par coup). La triple répétition *effective* et la règle des 50 coups terminent la partie (`get_outcome` dans `environment/chess_env.py`).
- **Ces récompenses intermédiaires ne servent pas à l'apprentissage** : le réseau n'apprend que de la cible `z` calculée en fin de partie (voir `--use_material_rewards` ci-dessous).

> ⚠️ **Modèles et shards v1.** Les modèles entraînés avec l'ancien encodage (17 plans, tête policy dense de 4 288 sorties) ne sont pas lisibles par ce code : leur chargement lève `LegacyModelError`. Une copie du code v1 se trouve dans `~/chess_RL_v1` : c'est depuis ce dossier qu'il faut les évaluer (`evaluate_elo.py`) ou y jouer. Les shards préparés avant l'encodage v2 sont refusés par `train_supervised.py` (version dans `meta.json`) : il faut les reconvertir avec `tools/prepare_supervised.py`.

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
| `quick` | 128 × 8 (ou `--blocks/--channels`) | 50 | 64 | 256 | gating chaque itération (lots de 16, 64 parties au plus), éval de 20 parties toutes les 2 |

*Options clés* (défauts entre parenthèses) :
- volume : `--num_games` (20), `--games_per_iteration` (25), `--train_steps_per_iteration`, `--value_only_iterations` (0), `--batch_size` (256), `--buffer_capacity` (100 000), `--lr` (1e-4 avec `--init_from`, sinon 1e-3), `--lr_decay` / `--no-lr_decay` (oui), `--lr_min_ratio` (0.1) ;
- recherche : `--num_simulations` (30, recherches complètes), `--full_search_fraction` (0.25), `--fast_simulations` (`num_simulations / 4`), `--prune_policy` / `--no-prune_policy` (oui), `--mcts_batch_size` (8), `--max_steps` (400), `--reuse_tree` (non), `--resign` (oui), `--resign_threshold` (-0.9), `--resign_control` (0.1), `--use_material_rewards` ;
- moteur : `--workers` (min(8, CPU − 2) ; 0 = séquentiel), `--parallel_games` (128), `--fp16` (oui ; `--no-fp16` pour l'inférence fp32 exacte) ;
- réseau (départ de zéro) : `--blocks` (8), `--channels` (128). Au chargement (`--init_from`, `--resume`, `evaluate.py`, `play_agent.py`), l'architecture est lue dans les poids ;
- évaluation et gating : `--eval_every` (4 itérations ; 0 = jamais), `--eval_games` (64), `--eval_opponent` (`reference`), `--eval_reference`, `--eval_opening_plies` (4, pair), `--eval_simulations` (= `--num_simulations`), `--gating`, `--gate_every` (2), `--gate_elo0` (0), `--gate_elo1` (25), `--gate_alpha` (0.1), `--gate_beta` (0.1), `--gate_batch` (32), `--gate_max_games` (256) ;
- fichiers : `--save_path`, `--resume`, `--init_from`, `--seed`, `--compile` ;
- rapport : `--report_dir` (`reports`), `--val_data` (aucun ; par exemple `data/shards/elite_v2`), `--strength_eval` / `--no-strength_eval` (oui).

#### Moteur rapide
- **Parallélisme** : le processus principal sert de serveur GPU ; `--workers` processus CPU font avancer `--parallel_games` parties en même temps et envoient leurs positions à évaluer. Le serveur les regroupe en un seul gros lot par réseau (des centaines de positions au lieu de 8). Chaque partie suit exactement la même logique qu'en séquentiel (tests d'identité au bit près dans `tests/test_engine.py`).
- **Inférence** (`--fp16`) : BatchNorm fusionnées dans les convolutions, poids fp16, CUDA Graphs. L'entraînement reste en fp32.
- **Réutilisation de l'arbre** (`--reuse_tree`) : après chaque coup, le sous-arbre du coup joué devient la racine ; ses visites comptent dans `--num_simulations`, et le bruit de Dirichlet est ré-appliqué. Mesure (supervisé, 60 parties) : environ 26 % d'évaluations réseau en moins, mais à `--num_simulations` égal le joueur est un peu plus faible (score 0.40 contre un arbre neuf) ; à coût égal (135 simulations avec réutilisation contre 100 sans), il fait jeu égal (0.525). C'est donc un réglage vitesse/qualité, pas un gain gratuit : **désactivée par défaut** (comportement d'origine), `--reuse_tree` pour l'activer.
- **Abandon calibré** (`--resign`) : un camp abandonne si la valeur de la racine reste sous le seuil pendant 3 de ses coups consécutifs ; la cible z vaut alors ±1, comme un mat. Le seuil est choisi automatiquement (le plus agressif ≤ `--resign_threshold` donnant ≤ 5 % de faux abandons) à partir des parties jouées sans abandon : toutes tant que la calibration n'est pas fiable (≥ 50 parties, ≥ 20 abandons potentiels), puis `--resign_control` = 10 % des parties. La calibration est conservée dans le `.ckpt`. Colonnes CSV : `resign_threshold`, `false_resign_rate`.
- `--games_per_iteration` doit être au moins égal à `--parallel_games` pour occuper le GPU (sinon la fin de chaque itération tourne avec peu de parties).
- **Progression** : pendant le self-play et chaque match, une barre indique les parties terminées, le nombre d'évaluations du réseau (qui augmente en continu : les premières parties ne finissent qu'au bout de plusieurs minutes) et, pour le self-play, l'avancement du run et sa fin estimée. Dans un terminal, la ligne se met à jour sur place ; quand la sortie est redirigée (`| tee`, fichier), une ligne est écrite toutes les 30 s.

| Mesure (RTX 2050, i5-12450H, réseau 128 × 8) | Débit |
|---|---|
| Self-play v1 (moteur séquentiel d'origine), 200 simulations | ~131 parties/h |
| Self-play v1, moteur parallèle, 200 simulations | ~1 170 parties/h (~48 coups/s) |
| Self-play v2, 200 simulations, tous coups complets (`--full_search_fraction 1`) | ~1 060 parties/h (~41 coups/s) |
| Self-play v2, réglages RL (25 % de recherches complètes à 200, rapides à 50, élagage) | ~1 470 parties/h (~24 positions enregistrées/s) |
| Réseau seul, inférence fp16 (lot 1024) / entraînement fp16 (lot 1024) | ~19 500 / ~6 000 positions/s, v1 comme v2 |

Mesures du 04/12/2026 avec des réseaux non entraînés (parties plus longues qu'avec un vrai modèle), à ±5 % près d'une mesure à l'autre. À nombre de simulations égal, la recherche v2 est environ 15 % plus lente que la v1 : la FPU réduite concentre la recherche, l'arbre est plus profond et chaque simulation joue plus de coups sur le CPU. Le réseau v2 a 4 fois moins de paramètres, mais il ne va pas plus vite : le calcul est dominé par le tronc, inchangé.

- **Entraînement par itérations** : chaque itération joue `--games_per_iteration` parties avec des poids figés, puis fait `--train_steps_per_iteration` pas de gradient (par défaut `max(1, 2 × positions_de_l'itération // batch_size)`), sur le buffer conservé d'une itération à l'autre. Viennent ensuite le gating (si activé), l'évaluation et la sauvegarde.
- `--value_only_iterations N` : pendant les N premières itérations du lancement **qui entraînent réellement** (une itération dont le buffer est encore trop petit ne compte pas), seule la perte de valeur est rétropropagée. La tête policy est figée, mais le tronc commun apprend : les sorties de la policy peuvent donc légèrement bouger.
- Sans `--lr`, le taux de départ vaut 1e-4 avec `--init_from` (affiner un modèle existant) et 1e-3 sinon. Il décroît ensuite en cosinus sur l'ensemble du run (`--num_games`), jusqu'à `--lr_min_ratio` × sa valeur de départ (`--no-lr_decay` pour un lr fixe). Avec `--resume`, le lr de départ est relu dans le `.ckpt`, et la décroissance reprend où elle en était si `--num_games` est inchangé ; un `--num_games` plus grand prolonge le run et étire la décroissance jusqu'au nouveau total. Le lr de chaque itération est écrit dans la colonne CSV `lr`.
- Le weight decay ne s'applique pas aux BatchNorm ni aux biais (`param_groups`).
- **Recherches complètes et rapides (KataGo)** : à chaque coup de self-play, on tire au sort une recherche complète (probabilité `--full_search_fraction`, `--num_simulations` simulations, bruit de Dirichlet) ou rapide (`--fast_simulations`, sans bruit). Seules les positions des recherches complètes entrent dans le buffer. Pour le même temps de calcul, les parties sont plus nombreuses et les cibles plus fiables. `--full_search_fraction 1` rend l'ancien comportement (tous les coups enregistrés).
- **Élagage des cibles** (`--prune_policy`) : dans pi, chaque coup autre que le plus visité perd les visites qu'il n'a reçues qu'à cause du bruit et de l'exploration (celles que sa valeur PUCT ne justifie pas face au meilleur coup). Le coup joué est toujours choisi sur les visites brutes.
- `--max_steps` compte les demi-coups joués par MCTS (recherches complètes et rapides, ouverture aléatoire non comprise) ; une partie qui l'atteint est notée `max_steps` et traitée comme une nulle pour la cible `z`.
- Les poids sont écrits dans `--save_path` (`saved_models/chess_agent.pt` par défaut) à la fin de chaque itération. Un checkpoint complet (poids, optimiseur, numéro de partie) est écrit à côté, en `.ckpt`.
- `--resume` charge le `.ckpt` s'il existe, **sinon** le `.pt` ; s'il n'y a ni l'un ni l'autre, c'est une erreur. Sans `--resume`, l'entraînement repart de zéro et écrase les fichiers existants.
- `--num_games` est le nombre **total** de parties du run, reprises comprises : après une interruption, relancer la même commande avec `--resume` finit le run (une reprise dont le total est déjà atteint est refusée). Le `.ckpt` et les poids sont écrits dans un fichier temporaire puis renommés : un Ctrl+C pendant une sauvegarde ne les corrompt pas.
- `--init_from FICHIER` démarre depuis d'autres poids (typiquement le modèle supervisé), avec un optimiseur neuf, **sans modifier ce fichier** : les résultats vont dans `--save_path`. Incompatible avec `--resume`.
- **Évaluation** (`--eval_every N`) : toutes les N itérations, `--eval_games` parties (jouées en parallèle, à `--eval_simulations`) contre chaque adversaire choisi par `--eval_opponent`. Avec `--gating`, c'est **`rl_best`** (le modèle qui compte) qui est évalué, sinon le candidat ; tant que `rl_best` est identique au modèle de départ, le match contre lui (score 0.5 garanti) n'est pas joué :
  - `random` : un joueur aléatoire ;
  - `reference` : le modèle de référence, c'est-à-dire par défaut le **modèle de départ du premier lancement** (le modèle supervisé avec `--init_from`), conservé dans le `.ckpt` et donc identique après chaque `--resume` ; ou le fichier donné par `--eval_reference` ;
  - `both` : les deux. Défaut : `reference`.

  Un score > 0.5 contre la référence signifie que le RL a amélioré le modèle. Le résultat s'affiche avec l'écart d'Elo et sa marge à 95 % (par exemple `+35 ± 60 Elo`) : sur 64 parties, seul un écart de plus de 60 à 80 Elo est significatif. Les scores sont aussi écrits dans le journal CSV (`eval_random_score`, `eval_reference_score`).
- **Gating** (`--gating`, comme AlphaGo Zero) : le self-play est joué par le **meilleur modèle validé**, pas par le modèle en cours d'entraînement. Toutes les `--gate_every` itérations d'entraînement, le candidat affronte ce meilleur modèle dans un **test séquentiel (SPRT)**, comme Fishtest pour Stockfish :
  - hypothèses : H0 « le candidat n'est pas meilleur » (`--gate_elo0`, 0 Elo) contre H1 « il est meilleur d'environ `--gate_elo1` » (25 Elo), avec des risques d'erreur `--gate_alpha` et `--gate_beta` (10 % chacun) ;
  - les parties se jouent par lots de `--gate_batch` (32, par paires d'ouvertures). Après chaque lot, le test conclut H1 (promotion), H0 (rejet), ou continue ; à `--gate_max_games` (256) sans conclusion, le candidat est rejeté ;
  - ordres de grandeur (simulation de 400 gatings avec 30 % de nulles, réglages par défaut) :

    | Écart réel | Promu | Parties jouées en moyenne |
    |---|---|---|
    | −25 Elo | 0 % | 200 |
    | 0 Elo | 3 % | 240 |
    | +25 Elo | 22 % | 240 |
    | +50 Elo | 72 % | 190 |
    | +70 Elo | 97 % | 140 |

    Le gating est donc sûr (presque aucune promotion à tort), mais il coûte cher : environ 240 parties par gating quand le candidat n'est pas nettement meilleur, et un petit progrès est souvent rejeté. Pour un gating moins coûteux et moins exigeant, `--gate_elo1 50` donne 7 % de promotions à tort pour environ 150 parties, et 79 % de promotions à +50 Elo ;
  - le promu est écrit dans `<save_path>_best.pt` (par exemple `saved_models/rl_best.pt`). Ce fichier est écrit dès le début du run (avec le modèle de départ), puis à chaque promotion : c'est lui qu'il faut utiliser pour jouer ou évaluer ;
  - le modèle de départ (l'ancre, conservée dans le `.ckpt`) sert de référence d'évaluation, plus de second filtre : le SPRT contrôle déjà les promotions chanceuses ;
  - colonnes CSV : `gate_score`, `gate_games`, `gate_llr`, `promoted`.
- **Le replay buffer est sauvegardé dans le `.ckpt`** (environ 30 Mo pour 100 000 positions) : un `--resume` repart avec les mêmes positions. C'est un tampon circulaire de positions compactes, avec pi creuse (au plus 96 coups par position) ; le tirage d'un lot coûte O(taille du lot).
- Un journal CSV (une ligne par partie) est écrit dans `logs/`. Les informations d'itération (`train_steps`, `value_only`, pertes, scores, `resign_threshold`, `false_resign_rate`) sont sur la dernière ligne de chaque itération. Les parties d'une itération étant jouées en parallèle, la colonne `seconds` est la durée moyenne par partie de la phase de self-play.
- **Rapport de fin d'entraînement RL** : `reports/<nom de --save_path>/report.md`, le même tableau de bord que pour le supervisé, avec `charts/*.svg`, `report.json` et `metrics.jsonl` (une ligne par itération ; l'historique continue à travers les `--resume`). Il contient :
  - un **verdict** à règles explicites : pas de nan, progrès significatif contre la référence, au moins une promotion, self-play non dégénéré (parties coupées < 10 %, nulles < 80 % sur le dernier quart), value utile sur les positions neuves (R² > 0), pas de sur-apprentissage du buffer, taille des mises à jour, faux abandons ≤ 5 %, étalon Elite ;
  - les **indicateurs clés** : dernière évaluation (Elo ± marge), promotions, répartition des résultats et motifs de nulle, longueur des parties, réutilisation du buffer, étalon Elite au départ et à la fin ;
  - l'**Elo contre Stockfish du modèle de départ puis de `rl_best`**, mesurés l'un après l'autre en fin de run avec les mêmes réglages (environ 2 h ; `--no-strength_eval` pour s'en passer), et l'écart dû au RL, dit significatif si les intervalles sont disjoints. Une seule mesure s'il n'y a eu aucune promotion, aucune pour le départ d'un réseau neuf ;
  - les **courbes**, chacune avec un guide de lecture : Elo contre la référence (promotions marquées), gating, résultats du self-play, longueur des parties, pertes P et V (lots du buffer et **positions neuves**), apport de la recherche, R² de la value, étalon Elite, lr, gradient, mises à jour, temps par phase ; puis un tableau par itération et la fiche d'identification (commande, commit, réglages, lancements).

  Les **positions neuves** sont celles de l'itération, mesurées *avant* l'entraînement : le réseau ne les a jamais vues, c'est la mesure honnête (au plus 20 000 par itération). On y mesure la perte V et son R², et l'**apport de la recherche** KL(π ‖ policy) : l'écart entre les cibles du MCTS et la policy brute du réseau. Proche de 0, la recherche n'apprend plus rien au réseau.
  L'**étalon Elite** (`--val_data`) mesure, à chaque évaluation, le modèle évalué sur 50 000 positions fixes de la validation des shards : top-1, R² de la value, coups illégaux, symétrie. Il dit si le RL fait oublier au réseau ce qu'il savait des parties humaines. Le calcul des coups légaux prend environ 12 s par lancement.
  Sur Ctrl+C, un rapport partiel est écrit. Un nouveau départ sans `--resume` sous le même nom renomme l'ancien rapport en `<nom>_<date>`. Pour régénérer un rapport : `python -m tools.run_report --rebuild reports/<nom>`.
- `--use_material_rewards` : pour les parties coupées par `--max_steps` (issue inconnue), la cible vaut `z = tanh(0.2 × différence de matériel en pions)` au lieu de 0. Une nulle réellement survenue vaut toujours 0. Dans nos essais courts, ce flag n'a pas amélioré les résultats (plus de nulles par répétition qu'avec la valeur par défaut) : à réserver à l'expérimentation.

### Pré-entraînement supervisé
```bash
python train_supervised.py --pgn_path data/games.pgn --epochs 3 --batch_size 256
```
*Options* : `--pgn_path`, `--save_path`, `--epochs`, `--lr`, `--batch_size`, `--shuffle_buffer` (50 000), `--max_games`, `--val_fraction` (0.02), `--max_val_positions`, `--fresh`, `--seed`.

- Les positions sont mélangées par blocs (`--shuffle_buffer`), une partie des parties sert à la validation (`--val_fraction`, avec perte et précision top-1 affichées), et seules les parties terminées (`1-0`, `0-1`, `1/2-1/2`) sont utilisées. Les parties perdues au temps, abandonnées sans être jouées ou arrêtées pour infraction (en-tête `Termination` : `Time forfeit`, `Abandoned`, `Rules infraction`) sont exclues : leur résultat ne dit rien de la position.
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
   python -m tools.prepare_supervised data/lichess_elite_*.zip --out data/shards/elite_v2
   ```
   - Les parties terminées sont gardées, sans filtre de niveau, **sauf** celles perdues au temps (environ 19 % des parties Elite), abandonnées ou arrêtées pour infraction, comme ci-dessus.
   - Une partie sur 50 va en validation (`--val_every`).
   - `meta.json` récapitule les parties et positions gardées et rejetées (avec le décompte des terminaisons exclues par motif, `rejected_terminations`) et la version d'encodage. `train_supervised.py` refuse des shards d'une autre version.
   - *Options* : `--workers`, `--shard_size` (1 M positions), `--val_every` (50), `--max_games` (pour un essai), `--overwrite`.
3. Entraîner un **nouveau** modèle :
   ```bash
   python train_supervised.py --data_dir data/shards/elite_v2 --save_path saved_models/supervised_elite.pt 2>&1 | tee logs/supervised_elite_console.txt
   ```
   - Le réseau fait 8 blocs × 128 canaux (`--blocks`, `--channels`), le même format que le RL. Il part de zéro, ou de `--init_from`.
   - Lots de 1024, 2 époques, lr maximal de 1e-3 avec montée sur `--warmup_steps` (1000) puis décroissance cosinus.
   - Précision mixte fp16 sur GPU (`--no-fp16` pour la désactiver). Les positions sont décodées sur le GPU.
   - Seuls `--mix_shards` shards (4) sont en RAM à la fois. Leurs positions sont mélangées entre elles, et l'ordre est déterministe pour une graine donnée.
   - **Toutes les `--save_every_minutes` (20)** : validation, puis écriture du `.pt`, du `.ckpt` (poids, optimiseur, position dans les données) et d'une ligne du CSV `logs/supervised_*.csv`. La validation porte sur `--max_val_positions` (200 000) positions de validation fixes **et** autant de positions d'entraînement fixes, mesurées de la même façon (l'écart entre les deux mesure le sur-apprentissage) : pertes P et V, précision top-1 et top-3 sur les coups légaux, R² de la value (part de variance expliquée ; 0 = pas mieux que « toujours la moyenne »), probabilité donnée aux coups illégaux, et symétrie Blancs/Noirs (écart de value entre 5 000 positions et leur miroir couleurs inversées). Environ 30 s.
   - **Meilleur modèle** : à chaque validation, si la perte de validation totale (P + V) est la meilleure vue, les poids sont aussi écrits dans `<save_path>_best.pt` (par exemple `saved_models/supervised_elite_best.pt`). Si la perte V de validation remonte pendant deux validations alors que celle d'entraînement baisse, un avertissement de sur-apprentissage s'affiche : c'est alors `_best.pt` qu'il faut utiliser.
   - **Arrêt et reprise** : Ctrl+C sauvegarde avant de quitter. On reprend exactement au même endroit avec :
     ```bash
     python train_supervised.py --data_dir data/shards/elite_v2 --save_path saved_models/supervised_elite.pt --resume
     ```
     Sans `--resume`, un `--save_path` existant est refusé : un modèle existant n'est jamais écrasé. `--resume` sans `.ckpt` est une erreur.
   - Le GPU doit être libre : ne pas lancer cet entraînement en même temps qu'un run RL.
   - **Rapport de fin d'entraînement** : `reports/<nom du modèle>/report.md`, un tableau de bord Markdown avec graphiques (`charts/*.svg`), plus `report.json` (toutes les valeurs) et `metrics.jsonl` (l'historique, qui continue à travers les `--resume`). Il contient :
     - un **verdict** (✅ / ⚠️ / ❌) calculé par des règles affichées : pas de nan, validation encore en baisse sur le dernier quart, taille des mises à jour des poids entre 1e-4 et 1e-2 par pas, pas de sur-apprentissage, R² de la value > 0,1, coups illégaux < 1 %, symétrie < 0,05 ;
     - les **indicateurs** du modèle final et de `_best.pt`, mesurés sur **toute** la validation ;
     - l'**Elo contre Stockfish** du meilleur des deux (niveaux 1320, 1500, 1700, 100 parties par niveau, 200 simulations, 0,1 s par coup pour Stockfish), comparé à la mesure précédente de `logs/elo_results.csv`. Environ 1 h ; `--no-strength_eval` pour s'en passer ;
     - les **courbes** : pertes d'entraînement et de validation, précision, lr, norme du gradient et part de clipping, taille relative des mises à jour (tronc, tête policy, tête value), symétrie ; avec, sous chaque graphique, comment le lire ;
     - l'**identification** de la run : commande, réglages, commit git, données, modèle, matériel, lancements et reprises.

     Sur Ctrl+C, un rapport partiel (sans évaluation finale ni Elo) est écrit. Pour une run lancée avant ce rapport, ou pour le régénérer :
     ```bash
     python -m tools.run_report --model saved_models/supervised_elite.pt --data_dir data/shards/elite_v2 --csv logs/supervised_AAAAMMJJ_HHMMSS.csv --elo
     python -m tools.run_report --rebuild reports/supervised_elite
     ```
4. Mesurer le résultat, puis affiner par RL :
   ```bash
   python evaluate_elo.py --model saved_models/supervised_elite.pt --levels 1320,1500,1700
   python train.py --preset finetune --init_from saved_models/supervised_elite.pt --save_path saved_models/rl_elite.pt
   ```

### Évaluation
```bash
python evaluate.py --model_a saved_models/chess_agent.pt --opponent random --games 10
python evaluate.py --model_a nouveau.pt --opponent model --model_b ancien.pt --games 20
```
Les parties se jouent par paires : chaque paire part d'une même ouverture aléatoire de `--opening_plies` demi-coups (4 par défaut, nombre pair obligatoire), A ayant les Blancs puis les Noirs. Sans cela, deux agents MCTS déterministes (température 0, sans bruit) rejoueraient toujours les deux mêmes parties. Le score vaut `(victoires + 0.5 × nulles) / parties`, affiché avec l'écart d'Elo et sa marge à 95 %. Autres options : `--num_simulations` (30), `--max_plies` (300, au-delà : nulle), `--seed`, `--compile`, `--workers` (parties jouées en parallèle ; 0 = séquentiel), `--parallel_games` (64), `--fp16`/`--no-fp16`, `--reuse_tree` (désactivé par défaut), `--search_b legacy` (B cherche avec les anciens réglages du MCTS : `c_puct` fixe de 1,41, coup non exploré à 0, sans nulle par double répétition ; pour mesurer leur effet avec un même réseau).

```bash
python evaluate.py --model_a m.pt --opponent model --model_b m.pt --search_b legacy --games 200 --num_simulations 200
```

**Réglages du MCTS** (`SearchConfig` dans `engine/mcts.py`, mêmes valeurs dans `MCTSAgent`) :
- coefficient d'exploration `c = 1,25 + log((N + 19 652 + 1) / 19 652)`, où N est le nombre de visites du nœud (AlphaZero) ;
- **FPU réduite** (comme Leela) : un coup non exploré vaut `Q(nœud) − 0,3 × √(somme des priors des coups déjà explorés)` au lieu de 0. Sans réduction à la racine quand le bruit de Dirichlet est actif, pour garder l'exploration du self-play ;
- une position répétée une fois dans l'arbre (double répétition) vaut une nulle : cela évite que la recherche tourne en rond ou compte sur une répétition.


### Estimer l'Elo
`evaluate_elo.py` fait jouer le modèle contre **Stockfish bridé** (`UCI_LimitStrength` + `UCI_Elo`) à plusieurs niveaux, puis retient l'Elo qui explique le mieux l'ensemble des résultats (maximum de vraisemblance), avec sa marge à 95 %.

1. Installer Stockfish 17. Le paquet d'Ubuntu 20.04 (Stockfish 11) est trop ancien, et le binaire officiel demande une `libstdc++` plus récente que celle d'Ubuntu 20.04 : on utilise celle de miniforge.
   ```bash
   mkdir -p ~/stockfish/lib && cd ~/stockfish
   wget https://github.com/official-stockfish/Stockfish/releases/download/sf_17/stockfish-ubuntu-x86-64-avx2.tar
   tar -xf stockfish-ubuntu-x86-64-avx2.tar --strip-components=1
   cp ~/miniforge3/lib/libstdc++.so.6 ~/miniforge3/lib/libgcc_s.so.1 ~/stockfish/lib/
   ```
   Puis créer le script d'appel `~/stockfish/stockfish` (et le rendre exécutable avec `chmod +x`) :
   ```sh
   #!/bin/sh
   DIR=$(dirname "$(readlink -f "$0")")
   LD_LIBRARY_PATH="$DIR/lib" exec "$DIR/stockfish-ubuntu-x86-64-avx2" "$@"
   ```
2. Lancer (le script `~/stockfish/stockfish` est trouvé automatiquement ; sinon `--stockfish CHEMIN`) :
   ```bash
   python evaluate_elo.py --model saved_models/rl_best.pt
   ```
*Options* : `--levels` (`1400,1800,2200`), `--games` par niveau (60), `--num_simulations` du bot (200), `--movetime` de Stockfish (0.1 s), `--opening_plies` (4, pair), `--max_plies` (300), `--workers`, `--parallel_games` (64), `--fp16`/`--no-fp16`, `--seed`, `--csv` (`logs/elo_results.csv`).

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
