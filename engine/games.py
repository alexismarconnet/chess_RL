"""
Parties de self-play et de match, écrites UNE seule fois sous forme de générateurs
(utilisées en séquentiel par Trainer.play_self_game / evaluate.play_game, et en parallèle par les workers).

Un « joueur » est une fonction  player(board, temperature, add_noise, root, sims=None, prune=False) -> générateur
renvoyant un SearchResult (engine.mcts) ; `sims` remplace le nombre de simulations, `prune` élague les cibles pi.
Les joueurs sans recherche ignorent ces deux options. Voir `scripted_player` pour envelopper un agent quelconque.
"""
import math
from collections import deque
import chess
from environment.chess_env import ChessEnvironment, material_diff_pawns
from environment.board_encoder import encode_position
from engine.mcts import SearchResult


def scripted_player(agent):
    """Enveloppe un agent possédant get_action_and_policy (sans demande d'évaluation au moteur)."""
    def player(board, temperature, add_noise, root, **_):
        move, policy = agent.get_action_and_policy(board, temperature=temperature, add_noise=add_noise)
        return SearchResult(move, policy, None, 0.0)
        yield  # noqa  (fait de cette fonction un générateur)
    return player


def random_player(rng):
    """Joueur uniforme (référence d'évaluation)."""
    def player(board, temperature, add_noise, root, **_):
        moves = list(board.legal_moves)
        return SearchResult(rng.choice(moves) if moves else None, None, None, 0.0)
        yield  # noqa
    return player


def winner_of(result: str):
    """chess.WHITE / chess.BLACK / None (nulle ou partie coupée) d'après le libellé de résultat."""
    if result.startswith("white_win"):
        return chess.WHITE
    if result.startswith("black_win"):
        return chess.BLACK
    return None


def compute_targets(history, result: str, final_board: chess.Board, use_material: bool):
    """
    Cibles z, du point de vue du joueur au trait de chaque position :
    ±1 pour une victoire (mat ou abandon), 0 pour une nulle ; pour une partie coupée (max_steps) :
    0, ou tanh(0.2 * différence de matériel) si `use_material` (une vraie nulle reste à 0).
    """
    winner = winner_of(result)
    zs = []
    for _, _, turn in history:
        if winner is not None:
            z = 1.0 if winner == turn else -1.0
        elif result == "max_steps" and use_material:
            z = math.tanh(0.2 * material_diff_pawns(final_board, turn))
        else:
            z = 0.0
        zs.append(z)
    return zs


def opening_length(rng, random_opening) -> int:
    """
    Nombre PAIR de demi-coups aléatoires d'ouverture, tiré uniformément dans [min, max] : chaque camp joue
    autant de coups au hasard, sinon le camp qui en joue un de plus part avec un handicap.
    """
    lo, hi = random_opening
    choices = [k for k in range(lo, hi + 1) if k % 2 == 0]
    if not choices:
        raise ValueError(f"random_opening={tuple(random_opening)} ne contient aucun nombre pair de demi-coups.")
    return choices[0] if len(choices) == 1 else rng.choice(choices)


def selfplay_game(env: ChessEnvironment, player, rng, max_steps: int = 400, temperature_moves: int = 30,
                  random_opening=(2, 4), reuse_tree: bool = False, resign=None, full_fraction: float = 1.0,
                  fast_simulations: int = None, prune: bool = False):
    """
    Générateur d'une partie de self-play (renvoie un dict, voir la fin).
    - Ouverture : un nombre PAIR (opening_length) de coups légaux aléatoires (non stockés).
    - Température 1.0 pendant `temperature_moves` coups, puis 0.
    - Randomisation du nombre de simulations (KataGo) : chaque coup est, avec la probabilité `full_fraction`,
      une recherche COMPLÈTE (simulations du joueur, bruit de Dirichlet, cibles élaguées si `prune`), seule
      enregistrée comme position d'entraînement ; sinon une recherche RAPIDE (`fast_simulations`, sans bruit),
      qui fait avancer la partie sans être enregistrée. full_fraction = 1 : toutes les recherches sont complètes.
    - `reuse_tree` : le sous-arbre du coup joué sert de racine au coup suivant.
    - `resign` : None (jamais d'abandon) ou dict {"threshold": t ou None, "consecutive": k, "control": bool}.
      Un camp abandonne quand la valeur de la racine (de son point de vue) reste sous t pendant k de ses
      coups consécutifs. Partie de contrôle : on n'abandonne pas, mais on mesure si l'abandon aurait été
      une erreur. Dans tous les cas, on renvoie pour chaque camp le seuil le plus haut qui l'aurait fait
      abandonner (« w ») pour calibrer t.
    """
    env.reset()
    done = False
    info = {}

    for _ in range(opening_length(rng, random_opening)):
        legal_moves = env.get_legal_moves()
        if not legal_moves:
            break
        _, _, done, info = env.step(rng.choice(legal_moves))
        if done:
            break

    steps = 0
    history = []          # (état compact, pi, joueur au trait) ; decode_compact(état) = env.get_state()
    root = None
    k = resign["consecutive"] if resign else 3
    windows = {chess.WHITE: deque(maxlen=k), chess.BLACK: deque(maxlen=k)}
    w_min = {chess.WHITE: 1.0, chess.BLACK: 1.0}   # max de fenêtre le plus bas, par camp
    resigned = None

    while not done and steps < max_steps:
        temperature = 1.0 if steps < temperature_moves else 0.0
        turn = env.board.turn
        full = full_fraction >= 1.0 or rng.random() < full_fraction
        if full:
            res = yield from player(env.board, temperature, True, root if reuse_tree else None, prune=prune)
        else:
            res = yield from player(env.board, temperature, False, root if reuse_tree else None,
                                    sims=fast_simulations)
        if res.move is None:
            break

        if full:
            history.append((encode_position(env.board)[1], res.policy, turn))

        if resign is not None:
            windows[turn].append(res.root_value)
            if len(windows[turn]) == k:
                w = max(windows[turn])
                w_min[turn] = min(w_min[turn], w)
                t = resign.get("threshold")
                if t is not None and not resign.get("control") and w < t:
                    resigned = turn
                    break

        _, _, done, info = env.step(res.move)
        steps += 1
        root = res.root.child(res.move) if (reuse_tree and res.root is not None) else None

    if resigned is not None:
        result = "black_win_resign" if resigned == chess.WHITE else "white_win_resign"
    else:
        result = info.get("result", "draw") if done else "max_steps"
    zs = compute_targets(history, result, env.board, env.use_material_rewards)
    return {
        "states": [h[0] for h in history],      # encodages compacts
        "policies": [h[1] for h in history],
        "zs": zs,
        "steps": steps,                         # coups joués (complets et rapides)
        "result": result,
        "resign_w": (w_min[chess.WHITE], w_min[chess.BLACK]),
        "winner": winner_of(result),
        "resigned": resigned is not None,
    }


def match_game(white, black, opening=None, max_plies: int = 300, reuse_tree: bool = False):
    """
    Générateur d'une partie d'évaluation (recherche déterministe : température 0, sans bruit).
    Renvoie "1-0", "0-1" ou "1/2-1/2" (nulle si max_plies est atteint).
    `opening` : coups joués d'office avant que les joueurs prennent la main (non comptés dans max_plies).
    `reuse_tree` : chaque joueur réutilise son propre arbre entre ses coups.
    """
    env = ChessEnvironment()
    env.reset()
    for move in opening or []:
        env.step(move)
    roots = {chess.WHITE: None, chess.BLACK: None}
    for _ in range(max_plies):
        turn = env.board.turn
        player = white if turn == chess.WHITE else black
        res = yield from player(env.board, 0.0, False, roots[turn] if reuse_tree else None)
        move = res.move
        if move is None:
            break
        if reuse_tree:
            roots[turn] = res.root
            for color in (chess.WHITE, chess.BLACK):   # chaque arbre suit le coup joué
                r = roots[color]
                roots[color] = r.child(move) if r is not None else None
        _, _, done, info = env.step(move)
        if done:
            result = info["result"]
            if result == "white_win":
                return "1-0"
            if result == "black_win":
                return "0-1"
            return "1/2-1/2"
    return "1/2-1/2"
