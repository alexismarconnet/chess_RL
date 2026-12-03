import os
import random
import torch
import numpy as np
import chess
from models import ChessNet, save_weights, load_weights, infer_arch, read_state_dict
from environment.board_encoder import board_to_tensor, legal_action_map


class BaseChessAgent:
    """
    Classe de base pour les agents d'échecs RL.
    Gère le réseau de neurones, l'encodage et le masquage des coups illégaux.

    - `self.net`   : le module PyTorch d'origine (paramètres, save/load, train/eval).
    - `self.model` : l'appelable utilisé pour l'inférence (= `self.net`, ou sa version
                     `torch.compile` si `compile_model=True`).
    """
    def __init__(self, model: torch.nn.Module = None, device: str = None, compile_model: bool = False):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.compile_model = compile_model
        self.net = (model if model is not None else ChessNet()).to(self.device)
        self.net.eval()
        # torch.compile est paresseux : les éventuelles erreurs apparaissent au premier forward,
        # d'où l'activation explicite (désactivée par défaut).
        self.model = torch.compile(self.net) if compile_model else self.net

    def _get_legal_logits(self, board: chess.Board):
        """
        Passe l'état dans le réseau et applique le masque des coups légaux.
        Renvoie (logits masqués, valeur, indices légaux, {indice: coup}).
        """
        state_t = torch.from_numpy(board_to_tensor(board)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.model(state_t)
            policy_logits = policy_logits.squeeze(0).float().cpu().numpy()
            value = value.squeeze(0).item()

        action_map = legal_action_map(board)
        legal_indices = np.fromiter(action_map.keys(), dtype=np.int64, count=len(action_map))

        if len(legal_indices) == 0:
            return None, value, legal_indices, action_map

        masked_logits = np.full_like(policy_logits, -1e9)
        masked_logits[legal_indices] = policy_logits[legal_indices]

        return masked_logits, value, legal_indices, action_map

    def select_action(self, board: chess.Board) -> chess.Move:
        raise NotImplementedError("La méthode select_action doit être implémentée par les sous-classes.")

    def save(self, path: str):
        save_weights(self.net, path)

    def load(self, path: str) -> bool:
        """Charge des poids (tout format produit par le projet). Renvoie False si le fichier n'existe pas."""
        if not os.path.exists(path):
            return False
        arch = infer_arch(read_state_dict(path, device="cpu"))
        if arch != {"num_blocks": self.net.num_blocks, "hidden_dim": self.net.hidden_dim}:
            self.set_net(ChessNet(**arch))   # le fichier fixe l'architecture (ex : petit réseau entraîné de zéro)
        load_weights(self.net, path, device=self.device)
        self.net.eval()
        return True

    def set_net(self, net: torch.nn.Module):
        """Remplace le réseau de l'agent (même appareil, même option torch.compile)."""
        self.net = net.to(self.device)
        self.net.eval()
        self.model = torch.compile(self.net) if self.compile_model else self.net


class RandomAgent:
    """Agent de référence jouant un coup légal uniformément au hasard (sans réseau)."""
    def __init__(self, seed: int = None):
        self.rng = random.Random(seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        moves = list(board.legal_moves)
        return self.rng.choice(moves) if moves else None


class GreedyAgent(BaseChessAgent):
    """Joue le coup légal de plus haut logit de policy."""
    def select_action(self, board: chess.Board) -> chess.Move:
        masked_logits, _, legal_indices, action_map = self._get_legal_logits(board)
        if len(legal_indices) == 0:
            return None
        return action_map[int(np.argmax(masked_logits))]


class EpsilonGreedyAgent(BaseChessAgent):
    """Greedy, mais joue un coup légal aléatoire avec probabilité epsilon."""
    def __init__(self, epsilon: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def select_action(self, board: chess.Board) -> chess.Move:
        masked_logits, _, legal_indices, action_map = self._get_legal_logits(board)
        if len(legal_indices) == 0:
            return None

        if np.random.rand() < self.epsilon:
            chosen_action = int(np.random.choice(legal_indices))
        else:
            chosen_action = int(np.argmax(masked_logits))
        return action_map[chosen_action]


class UCBAgent(BaseChessAgent):
    """
    Heuristique d'exploration « à la UCB » — ce n'est PAS un vrai UCB :
    score = logit de policy (utilisé comme pseudo-Q) + c * sqrt(ln(1 + N(s)) / (1 + N(s, a))).
    Les compteurs sont mémorisés par FEN ; la mémoire est vidée quand elle dépasse `max_states`.
    Sert d'agent de comparaison/jeu, pas d'agent d'entraînement.
    """
    def __init__(self, c_param: float = 1.41, max_states: int = 100_000, **kwargs):
        super().__init__(**kwargs)
        self.c_param = c_param
        self.max_states = max_states
        self.reset_memory()

    def reset_memory(self):
        self.visit_counts = {}
        self.state_visits = {}

    def select_action(self, board: chess.Board) -> chess.Move:
        masked_logits, _, legal_indices, action_map = self._get_legal_logits(board)
        if len(legal_indices) == 0:
            return None

        fen = board.fen()
        if fen not in self.visit_counts:
            if len(self.visit_counts) >= self.max_states:
                self.reset_memory()
            self.visit_counts[fen] = {int(act): 0 for act in legal_indices}
            self.state_visits[fen] = 0

        total_state_visits = self.state_visits[fen]

        ucb_scores = {}
        for act in legal_indices:
            act = int(act)
            n_a = self.visit_counts[fen][act]
            exploration_bonus = self.c_param * np.sqrt(np.log(1 + total_state_visits) / (1 + n_a))
            ucb_scores[act] = masked_logits[act] + exploration_bonus

        best_action = max(ucb_scores, key=ucb_scores.get)

        self.visit_counts[fen][best_action] += 1
        self.state_visits[fen] += 1

        return action_map[best_action]
