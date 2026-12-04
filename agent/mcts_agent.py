import numpy as np
import chess
from agent.base_agent import BaseChessAgent
from engine.mcts import MCTSNode, SearchConfig, search, run_sync  # noqa: F401  (MCTSNode réexporté)
from engine.gpu import evaluate_items


class MCTSAgent(BaseChessAgent):
    """
    Agent MCTS guidé par le réseau de neurones (inspiré d'AlphaZero).
    - Sélection PUCT, bruit de Dirichlet optionnel à la racine.
    - Évaluation par lots de `mcts_batch_size` feuilles, avec virtual loss pour que les
      descentes d'un même lot explorent des feuilles différentes.
    - Cache de transposition remis à zéro à chaque coup.
    La recherche elle-même est dans engine/mcts.py (partagée avec le moteur parallèle) ;
    cet agent l'exécute avec son propre réseau, un coup à la fois.
    """
    def __init__(self, num_simulations: int = 50, c_puct: float = 1.25, temperature: float = 1.0,
                 dirichlet_alpha: float = 0.3, dirichlet_epsilon: float = 0.25,
                 mcts_batch_size: int = 8, fp16: bool = False, c_puct_base: float = 19652.0,
                 fpu_reduction: float = 0.3, twofold_draw: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.c_puct_base = c_puct_base
        self.fpu_reduction = fpu_reduction
        self.twofold_draw = twofold_draw
        self.temperature = temperature
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.mcts_batch_size = max(1, mcts_batch_size)
        self.fp16 = fp16

    def search_config(self) -> SearchConfig:
        return SearchConfig(num_simulations=self.num_simulations, c_puct=self.c_puct, c_puct_base=self.c_puct_base,
                            fpu_reduction=self.fpu_reduction, twofold_draw=self.twofold_draw,
                            mcts_batch_size=self.mcts_batch_size, dirichlet_alpha=self.dirichlet_alpha,
                            dirichlet_epsilon=self.dirichlet_epsilon)

    def evaluate(self, net, items):
        """Évaluateur pour run_sync : répond aux demandes de la recherche avec le réseau de l'agent."""
        return evaluate_items(self.model, self.device, items, fp16=self.fp16)

    def search(self, board: chess.Board, temperature: float = None, add_noise: bool = False,
               rng=np.random, root: MCTSNode = None, num_simulations: int = None, prune: bool = False):
        """Générateur de recherche (voir engine.mcts.search) avec la configuration de l'agent."""
        if temperature is None:
            temperature = self.temperature
        return search(board, self.search_config(), self, add_noise=add_noise, temperature=temperature,
                      rng=rng, root=root, num_simulations=num_simulations, prune=prune)

    def get_action_and_policy(self, board: chess.Board, temperature: float = None, add_noise: bool = False):
        """
        Lance la recherche depuis `board` et renvoie (coup choisi, politique pi de taille NUM_ACTIONS),
        pi étant la distribution des visites des enfants de la racine.
        Renvoie (None, vecteur nul) si la position n'a aucun coup légal.
        """
        result = run_sync(self.search(board, temperature=temperature, add_noise=add_noise), self.evaluate)
        return result.move, result.policy

    def select_action(self, board: chess.Board, temperature: float = None) -> chess.Move:
        move, _ = self.get_action_and_policy(board, temperature=temperature)
        return move
