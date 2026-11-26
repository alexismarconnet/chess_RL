import argparse
import random
import numpy as np
import torch
import chess
from environment import ChessEnvironment
from agent import MCTSAgent, RandomAgent

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"


def choose_move(agent, board: chess.Board) -> chess.Move:
    """Coup d'évaluation : MCTS déterministe (température 0, sans bruit), sinon select_action."""
    if isinstance(agent, MCTSAgent):
        move, _ = agent.get_action_and_policy(board, temperature=0.0, add_noise=False)
        return move
    return agent.select_action(board)


def play_game(white, black, max_plies: int = 300) -> str:
    """Joue une partie et renvoie "1-0", "0-1" ou "1/2-1/2" (nulle si max_plies est atteint)."""
    env = ChessEnvironment()
    env.reset()
    for _ in range(max_plies):
        player = white if env.board.turn == chess.WHITE else black
        move = choose_move(player, env.board)
        if move is None:
            break
        _, _, done, info = env.step(move)
        if done:
            result = info["result"]
            if result == "white_win":
                return "1-0"
            if result == "black_win":
                return "0-1"
            return "1/2-1/2"
    return "1/2-1/2"


def play_match(agent_a, agent_b, num_games: int, max_plies: int = 300, verbose: bool = False) -> dict:
    """
    Fait jouer `num_games` parties entre A et B en alternant les couleurs (A a les Blancs aux parties paires).
    Renvoie {"wins", "draws", "losses", "score"} du point de vue de A (score = (V + 0.5 N) / parties).
    """
    wins = draws = losses = 0
    for g in range(num_games):
        a_is_white = (g % 2 == 0)
        white, black = (agent_a, agent_b) if a_is_white else (agent_b, agent_a)
        result = play_game(white, black, max_plies=max_plies)
        if result == "1/2-1/2":
            draws += 1
        elif (result == "1-0") == a_is_white:
            wins += 1
        else:
            losses += 1
        if verbose:
            print(f"Partie {g + 1}/{num_games} | A {'Blancs' if a_is_white else 'Noirs'} | {result}")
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
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile.")
    args = parser.parse_args()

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
        agent_b = MCTSAgent(num_simulations=args.num_simulations, temperature=0.0, compile_model=args.compile)
        if not agent_b.load(args.model_b):
            parser.error(f"Modèle B introuvable : {args.model_b}")

    stats = play_match(agent_a, agent_b, args.games, max_plies=args.max_plies, verbose=True)
    print(f"\nA : {stats['wins']} V / {stats['draws']} N / {stats['losses']} D | score = {stats['score']:.3f}")


if __name__ == "__main__":
    main()
