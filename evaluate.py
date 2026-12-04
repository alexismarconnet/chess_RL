import argparse
import random
import numpy as np
import torch
import chess
from environment import get_outcome
from agent import MCTSAgent, RandomAgent
from engine.mcts import run_sync
from engine.games import match_game
from engine.mcts import LEGACY_SEARCH
from engine.stats import format_elo
from training.trainer import sync_player, sync_evaluator

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"


def make_opening(plies: int, rng: random.Random) -> list:
    """Tire `plies` demi-coups légaux au hasard depuis la position initiale (sans finir la partie)."""
    if plies <= 0:
        return []
    while True:
        board = chess.Board()
        moves = []
        for _ in range(plies):
            move = rng.choice(list(board.legal_moves))
            board.push(move)
            moves.append(move)
            if get_outcome(board) is not None:
                break
        if get_outcome(board) is None:
            return moves


def play_game(white, black, max_plies: int = 300, opening=None, reuse_tree: bool = False) -> str:
    """
    Joue une partie et renvoie "1-0", "0-1" ou "1/2-1/2" (nulle si max_plies est atteint).
    Les agents MCTS jouent de façon déterministe (température 0, sans bruit) ; les autres via select_action.
    `opening` : liste de coups joués d'office avant que les agents prennent la main (non comptés dans max_plies).
    `reuse_tree` : chaque agent MCTS réutilise son arbre entre ses coups.
    """
    return run_sync(match_game(sync_player(white), sync_player(black), opening=opening, max_plies=max_plies,
                               reuse_tree=reuse_tree), sync_evaluator)


def _player_spec(agent, name):
    """Description d'un joueur pour le moteur parallèle (None si l'agent n'y est pas pris en charge)."""
    from engine.parallel import RANDOM_PLAYER, mcts_player_spec
    if isinstance(agent, MCTSAgent):
        return mcts_player_spec(name, agent.search_config())
    if isinstance(agent, RandomAgent):
        return RANDOM_PLAYER
    return None


def play_match(agent_a, agent_b, num_games: int, max_plies: int = 300, opening_plies: int = 4,
               rng: random.Random = None, verbose: bool = False, runner=None, reuse_tree: bool = False,
               progress=None) -> dict:
    """
    Fait jouer `num_games` parties entre A et B, par paires : chaque paire part d'une même ouverture
    aléatoire de `opening_plies` demi-coups, A ayant les Blancs dans la première partie et les Noirs
    dans la seconde. Sans ouverture, deux agents déterministes (MCTS à température 0) rejoueraient
    toujours les deux mêmes parties.
    - `runner` (engine.parallel.ParallelRunner ou SequentialRunner) : parties jouées par ce moteur
      (en parallèle pour ParallelRunner) ; sans runner, une par une dans ce processus.
    - `reuse_tree` : chaque agent MCTS réutilise son arbre entre ses coups.
    - `progress(parties finies, évaluations)` : indicateur d'avancement (engine.progress.Progress).
    Renvoie {"wins", "draws", "losses", "score"} du point de vue de A (score = (V + 0.5 N) / parties).
    """
    rng = rng or random.Random()
    openings, colors = [], []
    opening = []
    for g in range(num_games):
        a_is_white = (g % 2 == 0)
        if a_is_white:
            opening = make_opening(opening_plies, rng)
        openings.append(opening)
        colors.append(a_is_white)

    spec_a, spec_b = _player_spec(agent_a, "A"), _player_spec(agent_b, "B")
    if runner is not None and spec_a is not None and spec_b is not None:
        from engine.parallel import match_spec
        specs = [match_spec(spec_a if w else spec_b, spec_b if w else spec_a, o, max_plies, reuse_tree)
                 for o, w in zip(openings, colors)]
        nets = {name: agent.net for name, agent in (("A", agent_a), ("B", agent_b)) if isinstance(agent, MCTSAgent)}
        results = runner.run(specs, nets, progress=progress)
    else:
        results = []
        for o, w in zip(openings, colors):
            results.append(play_game(agent_a if w else agent_b, agent_b if w else agent_a, max_plies=max_plies,
                                     opening=o, reuse_tree=reuse_tree))
            if progress is not None:
                progress(len(results))

    wins = draws = losses = 0
    for g, (result, a_is_white, opening) in enumerate(zip(results, colors, openings)):
        if result == "1/2-1/2":
            draws += 1
        elif (result == "1-0") == a_is_white:
            wins += 1
        else:
            losses += 1
        if verbose:
            opening_txt = " ".join(m.uci() for m in opening) or "-"
            print(f"Partie {g + 1}/{num_games} | A {'Blancs' if a_is_white else 'Noirs'} | "
                  f"ouverture {opening_txt} | {result}")
    score = (wins + 0.5 * draws) / max(1, num_games)
    return {"wins": wins, "draws": draws, "losses": losses, "score": score}


def main():
    parser = argparse.ArgumentParser(description="Évalue un modèle MCTS contre un joueur aléatoire ou un autre modèle.")
    parser.add_argument("--model_a", type=str, default=DEFAULT_MODEL_PATH, help="Poids de l'agent évalué.")
    parser.add_argument("--opponent", type=str, choices=["random", "model"], default="random", help="Adversaire.")
    parser.add_argument("--model_b", type=str, default=None, help="Poids de l'adversaire (si --opponent model).")
    parser.add_argument("--games", type=int, default=10, help="Nombre de parties.")
    parser.add_argument("--num_simulations", type=int, default=30, help="Simulations MCTS par coup.")
    parser.add_argument("--max_plies", type=int, default=300, help="Demi-coups max par partie (au-delà : nulle).")
    parser.add_argument("--opening_plies", type=int, default=4,
                        help="Demi-coups aléatoires d'ouverture (nombre pair), communs à chaque paire de parties (0 = aucun).")
    parser.add_argument("--search_b", choices=["current", "legacy"], default="current",
                        help="Réglages MCTS de B : actuels, ou ceux d'avant la v2 (c_puct 1.41 fixe, coups non visités "
                             "à 0, pas de nulle par double répétition) pour mesurer leur effet avec le même réseau.")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Processus CPU du moteur parallèle (défaut : automatique ; 0 = parties une par une).")
    parser.add_argument("--parallel_games", type=int, default=64, help="Parties jouées simultanément.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                        help="Inférence rapide en fp16 (moteur parallèle, GPU). --no-fp16 : calcul fp32 exact.")
    parser.add_argument("--reuse_tree", action=argparse.BooleanOptionalAction, default=False,
                        help="Chaque agent réutilise son arbre MCTS d'un coup à l'autre.")
    args = parser.parse_args()
    if args.opening_plies % 2:
        parser.error("--opening_plies doit être pair (chaque camp joue autant de coups aléatoires).")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    agent_a = MCTSAgent(num_simulations=args.num_simulations, temperature=0.0, compile_model=args.compile)
    if not agent_a.load(args.model_a):
        print(f"Attention : '{args.model_a}' introuvable, l'agent A utilise des poids aléatoires.")

    if args.opponent == "random":
        agent_b = RandomAgent(seed=args.seed)
    else:
        if not args.model_b:
            parser.error("--model_b est requis avec --opponent model")
        search_b = LEGACY_SEARCH if args.search_b == "legacy" else {}
        agent_b = MCTSAgent(num_simulations=args.num_simulations, temperature=0.0, compile_model=args.compile,
                            **search_b)
        if not agent_b.load(args.model_b):
            parser.error(f"Modèle B introuvable : {args.model_b}")

    # Workers lancés une fois les modèles chargés (une erreur d'argument ne laisse aucun processus derrière elle)
    runner = None
    if args.workers != 0:
        from engine.parallel import ParallelRunner
        runner = ParallelRunner(workers=args.workers, parallel_games=args.parallel_games, seed=args.seed,
                                fp16=args.fp16)
    from engine.progress import Progress
    bar = Progress("Match", args.games)
    try:
        stats = play_match(agent_a, agent_b, args.games, max_plies=args.max_plies,
                           opening_plies=args.opening_plies, rng=random.Random(args.seed), verbose=True,
                           runner=runner, reuse_tree=args.reuse_tree, progress=bar)
    finally:
        bar.close()
        if runner is not None:
            runner.close()
    print(f"\nA : {stats['wins']} V / {stats['draws']} N / {stats['losses']} D | score = {stats['score']:.3f} | "
          f"{format_elo(stats['wins'], stats['draws'], stats['losses'])} (95 %)")


if __name__ == "__main__":
    main()
