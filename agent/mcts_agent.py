import math
import numpy as np
import torch
import chess
from agent.base_agent import BaseChessAgent
from environment.chess_env import get_outcome
from environment.board_encoder import (
    NUM_ACTIONS, board_to_tensor, legal_action_map, move_to_action, position_key,
)


class MCTSNode:
    """
    Nœud de l'arbre de recherche MCTS.

    CONVENTION DE SIGNE : `value_sum` (et donc `q_value`) est exprimé du point de vue du joueur
    qui a joué `self.move`, c'est-à-dire du joueur au trait dans le nœud PARENT.
    Ainsi, `_select_child` maximise directement `child.q_value` pour le joueur au trait du parent.
    Le nœud ne stocke pas d'échiquier : la position est reconstruite pendant la descente.
    """
    __slots__ = ("parent", "move", "children", "is_expanded", "visit_count", "value_sum", "prior")

    def __init__(self, parent=None, move: chess.Move = None, prior: float = 0.0):
        self.parent = parent
        self.move = move
        self.children = {}
        self.is_expanded = False
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTSAgent(BaseChessAgent):
    """
    Agent MCTS guidé par le réseau de neurones (inspiré d'AlphaZero).
    - Sélection PUCT, bruit de Dirichlet optionnel à la racine.
    - Évaluation par lots de `mcts_batch_size` feuilles, avec virtual loss pour que les
      descentes d'un même lot explorent des feuilles différentes.
    - Cache de transposition (clé : FEN + indicateur de répétition), remis à zéro à chaque coup.
    """
    VIRTUAL_LOSS = 1.0

    def __init__(self, num_simulations: int = 50, c_puct: float = 1.41, temperature: float = 1.0,
                 dirichlet_alpha: float = 0.3, dirichlet_epsilon: float = 0.25,
                 mcts_batch_size: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.mcts_batch_size = max(1, mcts_batch_size)
        self.eval_cache = {}

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def get_action_and_policy(self, board: chess.Board, temperature: float = None, add_noise: bool = False):
        """
        Lance la recherche depuis `board` et renvoie (coup choisi, politique pi de taille NUM_ACTIONS),
        pi étant la distribution des visites des enfants de la racine.
        Renvoie (None, vecteur nul) si la position n'a aucun coup légal.
        """
        if temperature is None:
            temperature = self.temperature
        self.eval_cache = {}

        root = MCTSNode()
        root_board = board.copy()
        root_key = position_key(root_board)
        self._evaluate([(root_key, root_board)])
        root_logits, _ = self.eval_cache[root_key]
        self._expand(root, root_board, root_logits, add_noise=add_noise)

        policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if not root.children:
            return None, policy

        sims_done = 0
        while sims_done < self.num_simulations:
            target = min(self.mcts_batch_size, self.num_simulations - sims_done)
            pending = self._collect_batch(root, root_board, target)

            # Évaluation : terminales d'abord, puis réseau en un seul appel pour les autres
            terminal_values = []
            to_eval = []
            for path, leaf_board in pending:
                tv = self._terminal_value(leaf_board)
                terminal_values.append(tv)
                if tv is None:
                    to_eval.append((position_key(leaf_board), leaf_board))
            self._evaluate(to_eval)

            # Expansion & rétropropagation
            for (path, leaf_board), tv in zip(pending, terminal_values):
                self._remove_virtual_loss(path)
                leaf = path[-1]
                if tv is not None:
                    value = tv
                else:
                    logits, v = self.eval_cache[position_key(leaf_board)]
                    if not leaf.is_expanded:
                        self._expand(leaf, leaf_board, logits)
                    # v est vu du joueur au trait dans la feuille ; le nœud stocke le point
                    # de vue du joueur qui y a mené -> on inverse le signe.
                    value = -v
                self._backpropagate(leaf, value)

            sims_done += len(pending)

        # Construction de pi et choix du coup
        moves = list(root.children.keys())
        visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float64)
        for m, n in zip(moves, visits):
            policy[move_to_action(m)] = n
        total = visits.sum()
        if total > 0:
            policy /= total

        if temperature == 0.0:
            chosen_move = moves[int(np.argmax(visits))]
        else:
            scaled = visits ** (1.0 / temperature)
            s = scaled.sum()
            probs = scaled / s if s > 0 else np.full(len(moves), 1.0 / len(moves))
            chosen_move = moves[int(np.random.choice(len(moves), p=probs))]

        return chosen_move, policy

    def select_action(self, board: chess.Board, temperature: float = None) -> chess.Move:
        move, _ = self.get_action_and_policy(board, temperature=temperature)
        return move

    # ------------------------------------------------------------------
    # Étapes internes
    # ------------------------------------------------------------------
    def _collect_batch(self, root: MCTSNode, root_board: chess.Board, target: int):
        """
        Effectue jusqu'à `target` descentes PUCT en appliquant une virtual loss sur chaque chemin.
        S'arrête plus tôt si une descente retombe sur une feuille déjà en attente dans le lot.
        Renvoie la liste [(chemin [racine, ..., feuille], échiquier de la feuille)].
        """
        pending = []
        pending_ids = set()
        for _ in range(target):
            node = root
            search_board = root_board.copy()
            path = [root]
            while node.is_expanded and node.children:
                node = self._select_child(node)
                search_board.push(node.move)
                path.append(node)

            if id(node) in pending_ids:
                break  # feuille déjà dans le lot : on évalue ce qu'on a

            self._apply_virtual_loss(path)
            pending_ids.add(id(node))
            pending.append((path, search_board))
        return pending

    def _apply_virtual_loss(self, path):
        for n in path[1:]:
            n.visit_count += 1
            n.value_sum -= self.VIRTUAL_LOSS

    def _remove_virtual_loss(self, path):
        for n in path[1:]:
            n.visit_count -= 1
            n.value_sum += self.VIRTUAL_LOSS

    @staticmethod
    def _terminal_value(board: chess.Board):
        """
        Renvoie None si la partie continue, sinon la valeur du point de vue du joueur qui vient
        de jouer : +1 s'il a maté, 0 pour une nulle (mêmes règles que l'environnement, cf. get_outcome).
        """
        outcome = get_outcome(board)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner != board.turn else -1.0

    def _evaluate(self, items):
        """
        Évalue en un seul appel réseau les positions [(clé, échiquier)] absentes du cache.
        Le cache contient (logits numpy, valeur du point de vue du joueur au trait).
        """
        keys, boards = [], []
        seen = set()
        for key, b in items:
            if key in self.eval_cache or key in seen:
                continue
            seen.add(key)
            keys.append(key)
            boards.append(b)
        if not boards:
            return

        states = torch.from_numpy(np.stack([board_to_tensor(b) for b in boards])).to(self.device)
        with torch.no_grad():
            logits_batch, values_batch = self.model(states)
        logits_batch = logits_batch.float().cpu().numpy()
        values_batch = values_batch.float().view(-1).cpu().numpy()

        for key, logits, value in zip(keys, logits_batch, values_batch):
            self.eval_cache[key] = (logits, float(value))

    def _expand(self, node: MCTSNode, board: chess.Board, policy_logits: np.ndarray, add_noise: bool = False):
        """Crée les enfants de `node` avec les priors (softmax des logits légaux, + Dirichlet éventuel)."""
        action_map = legal_action_map(board)
        node.is_expanded = True
        if not action_map:
            return

        actions = np.fromiter(action_map.keys(), dtype=np.int64, count=len(action_map))
        legal_logits = policy_logits[actions].astype(np.float64)
        exp_logits = np.exp(legal_logits - legal_logits.max())
        probs = exp_logits / exp_logits.sum()

        if add_noise:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
            probs = (1.0 - self.dirichlet_epsilon) * probs + self.dirichlet_epsilon * noise

        for act, prob in zip(actions, probs):
            move = action_map[int(act)]
            node.children[move] = MCTSNode(parent=node, move=move, prior=float(prob))

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """Formule PUCT (AlphaZero) : argmax Q(s,a) + c * P(s,a) * sqrt(sum N) / (1 + N(s,a))."""
        sum_visits = sum(child.visit_count for child in node.children.values())
        sqrt_sum_visits = math.sqrt(sum_visits + 1)

        best_score = -float("inf")
        best_child = None
        for child in node.children.values():
            u_score = self.c_puct * child.prior * sqrt_sum_visits / (1 + child.visit_count)
            score = child.q_value + u_score
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    @staticmethod
    def _backpropagate(node: MCTSNode, value: float):
        """Remonte `value` (point de vue du joueur ayant joué node.move) en alternant le signe."""
        current = node
        val = value
        while current is not None:
            current.visit_count += 1
            current.value_sum += val
            val = -val
            current = current.parent
