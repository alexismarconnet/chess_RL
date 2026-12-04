# GEMINI.md - Guide pour les Agents / Développeurs sur chess_RL

## 🎯 Vue d'ensemble du Projet
Projet d'Apprentissage par Renforcement (RL) pour les échecs (inspiré d'AlphaZero), basé sur `chess` (python-chess), `PyTorch` et `numpy`. Voir `README.md` pour l'utilisation.

## 📂 Architecture du Codebase
- `agent/` : décision (Random, Greedy, ε-Greedy, UCB heuristique, MCTS).
- `environment/` : règles (`chess_env.py`), encodage tenseur/action (`board_encoder.py`).
- `models/` : ResNet `ChessNet` (tête policy convolutive 8x8x73), `save_weights` / `load_weights`, `param_groups`.
- `engine/` : MCTS par lots (`mcts.py`, `SearchConfig`), parties en générateurs (`games.py`), moteur parallèle (`parallel.py`, `worker.py`, `gpu.py`), Elo et SPRT (`stats.py`), UCI (`uci.py`).
- `training/` : self-play (`trainer.py`), pertes (`losses.py`), replay buffer circulaire sauvegardé (`replay_buffer.py`), shards du supervisé (`shards.py`).
- `tools/` : interface Tkinter (`board_view.py`, `play_gui.py`).
- Scripts : `train.py`, `train_supervised.py`, `evaluate.py`, `evaluate_elo.py`, `play_agent.py` (`play.py` = alias), `tools/prepare_supervised.py`.

## ⚙️ Conventions et Règles de Développement
1. **Tailles** : `NUM_PLANES` (22), `NUM_ACTIONS` (4672), `COMPACT_SIZE` (17) et `ENCODING_VERSION` (2) sont définis UNIQUEMENT dans `environment/board_encoder.py`. Ne jamais les coder en dur ailleurs.
2. **Encodage relatif au joueur au trait** : le tenseur et les actions sont vus du joueur au trait (miroir vertical quand les Noirs jouent). `move_to_action(move, turn)` exige le trait ; passer par `legal_action_map(board)` et `action_to_move(action, board)` (qui renvoie `None` si l'action est inconnue). `decode_compact` (numpy) et `decode_compact_torch` (`engine/gpu.py`) doivent rester identiques. Toute modification de l'encodage doit incrémenter `ENCODING_VERSION` (vérifiée sur les shards) et garder `tests/test_encoder.py` et `tests/reference_mcts.py` cohérents.
2 bis. **Formats** : un modèle v1 lève `LegacyModelError` (`check_format`) ; le code v1 est copié dans `~/chess_RL_v1`.
3. **Signes des valeurs** :
   - sortie Value du réseau et cible `z` : point de vue du **joueur au trait** ;
   - `MCTSNode.value_sum` : point de vue du joueur **qui a joué `node.move`** (la valeur du réseau est donc inversée à la feuille) ;
   - récompense de `ChessEnvironment.step` : point de vue du joueur **qui vient de jouer**.
4. **Réseau** : optimiseurs construits avec `param_groups(net, wd)` (pas de weight decay sur BatchNorm et biais). `agent.net` est le module d'origine (paramètres, `save`/`load`, `train()`/`eval()`) ; `agent.model` est l'appelable d'inférence (compilé seulement avec `compile_model=True`). Toujours sauvegarder ou charger via `save_weights` / `load_weights` (gestion du préfixe `_orig_mod.` et des checkpoints complets).
5. **Fins de partie** : toujours passer par `environment.chess_env.get_outcome` (environnement ET MCTS). Ne jamais utiliser `outcome(claim_draw=True)` : python-chess y déclare nulle dès qu'une répétition est seulement *possible* au coup suivant. Dans l'arbre du MCTS seulement, une double répétition vaut nulle (`_leaf_status`, `SearchConfig.twofold_draw`).
6. **Masquage** : n'appliquer softmax ou argmax que sur les coups légaux.
6 bis. **Parties équitables** : toute ouverture aléatoire (self-play, `evaluate.py`, `evaluate_elo.py`) a un nombre pair de demi-coups. Les matchs se jouent par paires de couleurs inversées.
7. **Typage et docstrings** : garder les annotations et documenter les méthodes clés.

## 🚀 Commandes Utiles
```bash
python train.py --num_games 50 --num_simulations 30
python evaluate.py --model_a saved_models/chess_agent.pt --games 10
python play_agent.py
python -m pytest
```
