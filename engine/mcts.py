"""
Recherche MCTS guidée par le réseau (AlphaZero), écrite comme un GÉNÉRATEUR reprenable.

Le déroulement est exactement celui de l'ancien `MCTSAgent.get_action_and_policy` :
racine évaluée puis développée (bruit de Dirichlet optionnel), lots de `mcts_batch_size` descentes
PUCT avec virtual loss, positions terminales évaluées par les règles, autres feuilles évaluées
par le réseau en un seul lot, puis expansion et rétropropagation dans l'ordre des descentes.

La seule différence : au lieu d'appeler le réseau, la recherche CÈDE une demande
    ("eval", net, items)   avec items = [(clé, encodage compact, indices des coups légaux), ...]
et reprend quand on lui renvoie la liste [(logits des coups légaux, valeur), ...] correspondante.
Ainsi, un même code sert à jouer une partie seule (run_sync) ou des centaines de parties en
parallèle dont les demandes sont regroupées en un seul appel GPU (engine/parallel.py).

CONVENTION DE SIGNE : `value_sum` (et donc Q) est vu du joueur qui a joué `node.move`.
La valeur du réseau est vue du joueur au trait dans la feuille : on l'inverse (-v).
"""
import math
from dataclasses import dataclass
import numpy as np
import chess
from environment.board_encoder import NUM_ACTIONS, encode_position, move_to_action

VIRTUAL_LOSS = 1.0


class MCTSNode:
    """
    Nœud de l'arbre. Les statistiques des ENFANTS sont stockées dans des tableaux du nœud
    (dans l'ordre des coups légaux) :
      moves[i], actions[i]  coup i et son indice d'action ;
      priors[i]             prior P ;
      child_n[i], child_w[i] visites N et somme des valeurs W du coup i, W étant vue du joueur
                            qui joue ce coup (le joueur au trait dans ce nœud).
    Les objets enfants ne sont créés qu'à leur première visite (dict `children`, clé = indice i).
    La racine n'a pas de statistiques propres (elles ne servent à rien).
    """
    __slots__ = ("parent", "index", "move", "is_expanded", "moves", "actions", "priors",
                 "child_n", "child_w", "children")

    def __init__(self, parent=None, index: int = -1, move: chess.Move = None):
        self.parent = parent
        self.index = index
        self.move = move
        self.is_expanded = False
        self.moves = []
        self.actions = None
        self.priors = None
        self.child_n = None
        self.child_w = None
        self.children = {}

    @property
    def visit_count(self) -> int:
        return int(self.parent.child_n[self.index]) if self.parent is not None else 0

    @property
    def value_sum(self) -> float:
        return float(self.parent.child_w[self.index]) if self.parent is not None else 0.0

    @property
    def q_value(self) -> float:
        n = self.visit_count
        return self.value_sum / n if n else 0.0

    def child(self, move: chess.Move):
        """Nœud enfant (déjà visité) correspondant à `move`, ou None."""
        if not self.is_expanded:
            return None
        for i, m in enumerate(self.moves):
            if m == move:
                return self.children.get(i)
        return None


@dataclass(frozen=True)
class SearchConfig:
    num_simulations: int = 50
    c_puct: float = 1.41
    mcts_batch_size: int = 8
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25


@dataclass
class SearchResult:
    move: chess.Move            # coup choisi (None si aucun coup légal)
    policy: np.ndarray          # pi : distribution des visites des enfants de la racine (NUM_ACTIONS,)
    root: MCTSNode              # racine (pour réutiliser l'arbre au coup suivant)
    root_value: float           # valeur estimée par la recherche, du point de vue du joueur au trait


def run_sync(gen, evaluator):
    """
    Exécute un générateur (recherche ou partie) en répondant à ses demandes d'évaluation
    avec `evaluator(net, items)`. Renvoie la valeur finale du générateur.
    """
    try:
        request = next(gen)
        while True:
            _, net, items = request
            request = gen.send(evaluator(net, items))
    except StopIteration as stop:
        return stop.value


def _select_child(node: MCTSNode, c_puct: float) -> MCTSNode:
    """
    Formule PUCT (AlphaZero) : argmax Q(s,a) + c * P(s,a) * sqrt(sum N) / (1 + N(s,a)), avec Q = 0 si N = 0.
    Calcul vectorisé, mêmes opérations flottantes et même ordre que la boucle d'origine
    (premier maximum en cas d'égalité).
    """
    n = node.child_n
    sqrt_sum_visits = math.sqrt(int(n.sum()) + 1)
    q = np.zeros(len(n), dtype=np.float64)
    visited = n > 0
    q[visited] = node.child_w[visited] / n[visited]
    score = q + c_puct * node.priors * sqrt_sum_visits / (1 + n)
    i = int(np.argmax(score))
    child = node.children.get(i)
    if child is None:
        child = node.children[i] = MCTSNode(parent=node, index=i, move=node.moves[i])
    return child


def _leaf_status(board: chess.Board):
    """
    Une seule génération des coups légaux par feuille. Renvoie (valeur terminale ou None, coups légaux).
    Valeur terminale du point de vue du joueur qui vient de jouer : +1 s'il a maté, 0 pour une nulle.
    Mêmes règles que environment.chess_env.get_outcome : mat, pat, matériel insuffisant,
    75 coups / quintuple répétition (automatiques), triple répétition effective, règle des 50 coups.
    """
    legal = list(board.generate_legal_moves())
    if not legal:
        return (1.0 if board.is_check() else 0.0), legal
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
        return 0.0, legal
    return None, legal


def _backpropagate(node: MCTSNode, value: float):
    """Remonte `value` (point de vue du joueur ayant joué node.move) en alternant le signe."""
    val = value
    while node.parent is not None:
        parent = node.parent
        parent.child_n[node.index] += 1
        parent.child_w[node.index] += val
        val = -val
        node = parent


def _apply_noise(root: MCTSNode, cfg: SearchConfig, rng):
    """Mélange un bruit de Dirichlet aux priors des enfants de la racine."""
    noise = rng.dirichlet([cfg.dirichlet_alpha] * len(root.moves))
    root.priors = (1.0 - cfg.dirichlet_epsilon) * root.priors + cfg.dirichlet_epsilon * noise


def _expand(node: MCTSNode, entry, cfg: SearchConfig, add_noise: bool, rng):
    """Développe `node` : priors = softmax des logits légaux (+ Dirichlet éventuel)."""
    actions, moves, legal_logits, _ = entry
    node.is_expanded = True
    node.moves = moves
    node.actions = actions
    k = len(actions)
    node.child_n = np.zeros(k, dtype=np.int64)
    node.child_w = np.zeros(k, dtype=np.float64)
    if k == 0:
        node.priors = np.zeros(0, dtype=np.float64)
        return
    logits = legal_logits.astype(np.float64)
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    if add_noise:
        noise = rng.dirichlet([cfg.dirichlet_alpha] * k)
        probs = (1.0 - cfg.dirichlet_epsilon) * probs + cfg.dirichlet_epsilon * noise
    node.priors = probs


def search(board: chess.Board, cfg: SearchConfig, net, add_noise: bool = False, temperature: float = 0.0,
           rng=np.random, root: MCTSNode = None):
    """
    Générateur de recherche MCTS depuis `board` (non modifié). Voir le docstring du module.
    - `net` : identifiant du réseau, recopié tel quel dans les demandes d'évaluation.
    - `rng` : source d'aléa (bruit de Dirichlet, tirage du coup) ; np.random par défaut.
    - `root` : sous-arbre à réutiliser (racine = position `board`), ou None pour un arbre neuf.
      Les visites déjà présentes comptent dans `num_simulations` (au moins 1 nouvelle simulation).
    Renvoie un SearchResult.
    """
    cache = {}  # clé -> (indices des coups légaux, coups, logits légaux, valeur), remis à zéro à chaque coup

    def evaluate(leaves):
        """leaves : [(clé, encodage compact, coups légaux)] -> remplit le cache (une demande au réseau)."""
        items, meta, seen = [], [], set()
        for key, compact, legal in leaves:
            if key in cache or key in seen:
                continue
            seen.add(key)
            action_map = {move_to_action(m): m for m in legal}
            actions = np.fromiter(action_map.keys(), dtype=np.int64, count=len(action_map))
            items.append((key, compact, actions))
            meta.append((key, actions, list(action_map.values())))
        if not items:
            return
        results = yield ("eval", net, items)
        for (key, actions, moves), (legal_logits, value) in zip(meta, results):
            cache[key] = (actions, moves, legal_logits, float(value))

    work = board.copy()
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)

    reuse = root is not None and root.is_expanded and len(root.moves) > 0
    if reuse:
        root.parent = None
        root.index = -1
        root.move = None
        if add_noise:
            _apply_noise(root, cfg, rng)
        sims_target = max(1, cfg.num_simulations - int(root.child_n.sum()))
    else:
        root = MCTSNode()
        root_key, root_compact = encode_position(work)
        yield from evaluate([(root_key, root_compact, list(work.generate_legal_moves()))])
        _expand(root, cache[root_key], cfg, add_noise, rng)
        sims_target = cfg.num_simulations

    if not root.moves:
        return SearchResult(None, policy, root, 0.0)

    sims_done = 0
    while sims_done < sims_target:
        target = min(cfg.mcts_batch_size, sims_target - sims_done)

        # 1. Descentes PUCT avec virtual loss (push/pop sur un seul échiquier)
        pending = []        # [(chemin, valeur terminale ou None, clé)]
        pending_ids = set()
        to_eval = []
        for _ in range(target):
            node = root
            path = [root]
            while node.is_expanded and node.moves:
                node = _select_child(node, cfg.c_puct)
                work.push(node.move)
                path.append(node)

            if id(node) in pending_ids:
                for _ in range(len(path) - 1):
                    work.pop()
                break  # feuille déjà dans le lot : on évalue ce qu'on a

            for n in path[1:]:  # virtual loss
                n.parent.child_n[n.index] += 1
                n.parent.child_w[n.index] -= VIRTUAL_LOSS
            pending_ids.add(id(node))

            tv, legal = _leaf_status(work)
            key = None
            if tv is None:
                key, compact = encode_position(work)
                if key not in cache:
                    to_eval.append((key, compact, legal))
            pending.append((path, tv, key))
            for _ in range(len(path) - 1):
                work.pop()

        # 2. Évaluation des feuilles non terminales en un seul appel
        yield from evaluate(to_eval)

        # 3. Expansion et rétropropagation, dans l'ordre des descentes
        for path, tv, key in pending:
            for n in path[1:]:  # retrait de la virtual loss
                n.parent.child_n[n.index] -= 1
                n.parent.child_w[n.index] += VIRTUAL_LOSS
            leaf = path[-1]
            if tv is not None:
                value = tv
            else:
                entry = cache[key]
                if not leaf.is_expanded:
                    _expand(leaf, entry, cfg, False, rng)
                value = -entry[3]
            _backpropagate(leaf, value)

        sims_done += len(pending)

    # 4. pi, coup choisi, valeur de la racine
    visits = root.child_n.astype(np.float64)
    policy[root.actions] = visits
    total = visits.sum()
    if total > 0:
        policy /= total

    moves = root.moves
    if temperature == 0.0:
        chosen = int(np.argmax(visits))
    else:
        scaled = visits ** (1.0 / temperature)
        s = scaled.sum()
        probs = scaled / s if s > 0 else np.full(len(moves), 1.0 / len(moves))
        chosen = int(rng.choice(len(moves), p=probs))

    n_total = int(root.child_n.sum())
    root_value = float(root.child_w.sum()) / n_total if n_total else 0.0
    return SearchResult(moves[chosen], policy, root, float(root_value))
