# GEMINI.md - Guide pour les Agents / Développeurs sur chess_RL

## 🎯 Vue d'ensemble du Projet
Projet d'Apprentissage par Renforcement (RL) pour les échecs (inspiré d'AlphaZero), basé sur `chess` (python-chess), `PyTorch` et `numpy`. Voir `README.md` pour l'utilisation.

## 📂 Architecture du Codebase
- `agent/` : décision (Random, Greedy, ε-Greedy, UCB heuristique, MCTS).
- `environment/` : règles (`chess_env.py`), encodage tenseur/action (`board_encoder.py`).
- `models/` : ResNet `ChessNet`, `save_weights` / `load_weights`.
- `training/` : self-play (`trainer.py`), pertes (`losses.py`), replay buffer (`replay_buffer.py`).
- `tools/` : interface Tkinter (`board_view.py`, `play_gui.py`).
- Scripts : `train.py`, `train_supervised.py`, `evaluate.py`, `play_agent.py` (`play.py` = alias).

## ⚙️ Conventions et Règles de Développement
1. **Tailles** : `NUM_PLANES` (17) et `NUM_ACTIONS` (4288) sont définis UNIQUEMENT dans `environment/board_encoder.py`. Ne jamais les coder en dur ailleurs.
2. **Encodage des actions** : passer par `move_to_action`, `legal_action_map` et `action_to_move` (qui renvoie `None` si l'action est inconnue). Toute modification doit garder `tests/test_encoder.py` vert.
3. **Signes des valeurs** :
   - sortie Value du réseau et cible `z` : point de vue du **joueur au trait** ;
   - `MCTSNode.value_sum` : point de vue du joueur **qui a joué `node.move`** (la valeur du réseau est donc inversée à la feuille) ;
   - récompense de `ChessEnvironment.step` : point de vue du joueur **qui vient de jouer**.
4. **Réseau** : `agent.net` est le module d'origine (paramètres, `save`/`load`, `train()`/`eval()`) ; `agent.model` est l'appelable d'inférence (compilé seulement avec `compile_model=True`). Toujours sauvegarder ou charger via `save_weights` / `load_weights` (gestion du préfixe `_orig_mod.` et des checkpoints complets).
5. **Fins de partie** : toujours passer par `environment.chess_env.get_outcome` (environnement ET MCTS). Ne jamais utiliser `outcome(claim_draw=True)` : python-chess y déclare nulle dès qu'une répétition est seulement *possible* au coup suivant.
6. **Masquage** : n'appliquer softmax ou argmax que sur les coups légaux.
7. **Typage et docstrings** : garder les annotations et documenter les méthodes clés.

## 🚀 Commandes Utiles
```bash
python train.py --num_games 50 --num_simulations 30
python evaluate.py --model_a saved_models/chess_agent.pt --games 10
python play_agent.py
python -m pytest
```
