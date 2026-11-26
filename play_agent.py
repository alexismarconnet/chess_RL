import argparse
import queue
import threading
import tkinter as tk
import chess
from agent import RandomAgent, GreedyAgent, EpsilonGreedyAgent, UCBAgent, MCTSAgent
from tools.board_view import BoardView

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"


class ChessAgentGUI(BoardView):
    """
    Humain contre agent IA. L'agent réfléchit dans un thread séparé (l'interface reste fluide) ;
    son coup est récupéré par le thread Tk via une file scrutée avec `after`.
    """
    def __init__(self, root: tk.Tk, agent, human_color: chess.Color):
        self.agent = agent
        self.human_color = human_color
        self.thinking = False
        self.generation = 0            # invalide le coup d'une réflexion lancée avant "Nouvelle Partie"
        self.ai_queue = queue.Queue()
        side = "Blancs" if human_color == chess.WHITE else "Noirs"
        super().__init__(root, title=f"Chess RL - Humain ({side}) contre Agent IA", geometry="600x720")
        self._maybe_start_ai()

    def can_human_play(self) -> bool:
        return (not self.thinking and not self.env.is_game_over()
                and self.env.board.turn == self.human_color)

    def status_text(self) -> str:
        if self.thinking:
            return "L'agent réfléchit..."
        return super().status_text()

    def on_move_played(self, done: bool, info: dict):
        super().on_move_played(done, info)
        if not done:
            self._maybe_start_ai()

    def reset_game(self):
        self.generation += 1
        self.thinking = False
        super().reset_game()
        self._maybe_start_ai()

    def _maybe_start_ai(self):
        board = self.env.board
        if self.thinking or self.env.is_game_over() or board.turn == self.human_color:
            return
        self.thinking = True
        self.draw_board()
        generation = self.generation
        board_copy = board.copy()

        def worker():
            try:
                move = self.agent.select_action(board_copy)
            except Exception as e:  # remonté au thread Tk
                move = e
            self.ai_queue.put((generation, move))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, self._poll_ai)

    def _poll_ai(self):
        try:
            generation, move = self.ai_queue.get_nowait()
        except queue.Empty:
            self.root.after(50, self._poll_ai)
            return
        if generation != self.generation:
            return  # résultat d'une partie abandonnée
        self.thinking = False
        if isinstance(move, Exception):
            self.draw_board()
            raise move
        if move is not None and move in self.env.board.legal_moves:
            self.play_move(move)
        else:
            self.draw_board()


def build_agent(strategy: str, num_simulations: int, compile_model: bool):
    if strategy == "random":
        return RandomAgent()
    if strategy == "greedy":
        return GreedyAgent(compile_model=compile_model)
    if strategy == "epsilon":
        return EpsilonGreedyAgent(epsilon=0.0, compile_model=compile_model)
    if strategy == "ucb":
        return UCBAgent(c_param=1.41, compile_model=compile_model)
    # Contre un humain : MCTS déterministe (température 0, sans bruit)
    return MCTSAgent(num_simulations=num_simulations, temperature=0.0, compile_model=compile_model)


def main():
    parser = argparse.ArgumentParser(description="Jouer contre l'agent RL avec interface graphique.")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin du modèle.")
    parser.add_argument("--num_simulations", type=int, default=100, help="Nombre de simulations MCTS.")
    parser.add_argument("--strategy", type=str, choices=["mcts", "greedy", "epsilon", "ucb", "random"],
                        default="mcts", help="Stratégie de l'agent.")
    parser.add_argument("--color", type=str, choices=["white", "black"], default="white", help="Votre couleur.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile.")
    args = parser.parse_args()

    agent = build_agent(args.strategy, args.num_simulations, args.compile)
    if hasattr(agent, "load"):
        if agent.load(args.model_path):
            print(f"Modèle chargé depuis '{args.model_path}'.")
        else:
            print(f"Attention : aucun modèle trouvé à '{args.model_path}'. Poids aléatoires.")

    human_color = chess.WHITE if args.color == "white" else chess.BLACK
    root = tk.Tk()
    ChessAgentGUI(root, agent, human_color)
    root.mainloop()


if __name__ == "__main__":
    main()
