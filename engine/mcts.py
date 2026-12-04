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
                 "child_n", "child_w", "children", "nn_value")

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
        self.nn_value = 0.0     # valeur du réseau pour ce nœud, vue du joueur au trait (sert à la FPU)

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
    """
    - c_puct, c_puct_base : coefficient d'exploration croissant (AlphaZero),
      c = c_puct + log((N + c_puct_base + 1) / c_puct_base), N = visites du nœud.
    - fpu_reduction : valeur d'un coup jamais visité = Q du nœud - fpu_reduction * sqrt(somme des priors visités)
      (« first play urgency » réduite, comme Leela) ; réduction 0 à la racine quand le bruit est actif.
      None : un coup jamais visité vaut 0 (comportement d'origine).
    - twofold_draw : une position déjà apparue (double répétition) est une nulle dans l'arbre.
    """
    num_simulations: int = 50
    c_puct: float = 1.25
    c_puct_base: float = 19652.0
    fpu_reduction: float = 0.3      # None : Q = 0 pour un coup jamais visité
    twofold_draw: bool = True
    mcts_batch_size: int = 8
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25


# Réglages de la recherche avant la version 2 (comparaison : evaluate.py --search_b legacy)
LEGACY_SEARCH = dict(c_puct=1.41, c_puct_base=float("inf"), fpu_reduction=None, twofold_draw=False)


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


def exploration_coefficient(cfg: SearchConfig, total_visits: int) -> float:
    """c(N) = c_puct + log((N + c_base + 1) / c_base) : l'exploration croît lentement avec les visites."""
    if math.isinf(cfg.c_puct_base):
        return cfg.c_puct
    return cfg.c_puct + math.log((total_visits + cfg.c_puct_base + 1) / cfg.c_puct_base)


def _select_child(node: MCTSNode, cfg: SearchConfig, fpu_reduction) -> MCTSNode:
    """
    Formule PUCT : argmax Q(s,a) + c(N) * P(s,a) * sqrt(N + 1) / (1 + N(s,a)), N = somme des visites des enfants.
    Q d'un coup jamais visité : Q du nœud - fpu_reduction * sqrt(somme des priors des coups visités),
    Q du nœud = (valeur du réseau + somme des W des enfants) / (1 + N), vue du joueur au trait ;
    0 si fpu_reduction est None.
    Premier maximum en cas d'égalité (mêmes opérations que tests/reference_mcts.py).
    """
    n = node.child_n
    total = int(n.sum())
    sqrt_sum_visits = math.sqrt(total + 1)
    c = exploration_coefficient(cfg, total)
    visited = n > 0
    if fpu_reduction is None:
        fpu_value = 0.0
    else:
        q_node = (node.nn_value + float(node.child_w.sum())) / (1 + total)
        fpu_value = q_node - fpu_reduction * math.sqrt(float(node.priors[visited].sum()))
    q = np.divide(node.child_w, n, out=np.full(len(n), fpu_value, dtype=np.float64), where=visited)
    score = q + c * node.priors * sqrt_sum_visits / (1 + n)
    i = int(np.argmax(score))
    child = node.children.get(i)
    if child is None:
        child = node.children[i] = MCTSNode(parent=node, index=i, move=node.moves[i])
    return child


def _leaf_status(board: chess.Board, twofold_draw: bool = True):
    """
    Une seule génération des coups légaux par feuille. Renvoie (valeur terminale ou None, coups légaux).
    Valeur terminale du point de vue du joueur qui vient de jouer : +1 s'il a maté, 0 pour une nulle.
    Règles de environment.chess_env.get_outcome (mat, pat, matériel insuffisant, triple répétition,
    50 coups), plus, si `twofold_draw`, la double répétition : une position déjà apparue est comptée
    nulle dans l'arbre (comme Leela), ce qui évite les boucles de coups.
    """
    legal = list(board.generate_legal_moves())
    if not legal:
        return (1.0 if board.is_check() else 0.0), legal
    if board.is_insufficient_material() or board.halfmove_clock >= 100 \
            or board.is_repetition(2 if twofold_draw else 3):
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
    actions, moves, legal_logits, value = entry
    node.is_expanded = True
    node.nn_value = value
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


def prune_policy(root: MCTSNode, cfg: SearchConfig) -> np.ndarray:
    """
    Visites « utiles » des coups de la racine (élagage des cibles de policy, KataGo) : pour chaque coup autre
    que le plus visité, on retire les visites dues seulement à l'exploration (bruit de Dirichlet, terme PUCT),
    en gardant le plus petit nombre n' tel que son score PUCT ne dépasse pas celui du meilleur coup.
    Un coup réduit à 1 visite ou moins est retiré. Le meilleur coup garde toutes ses visites.
    """
    n = root.child_n.astype(np.float64)
    total = n.sum()
    if total <= 0:
        return n
    best = int(np.argmax(n))
    c = exploration_coefficient(cfg, int(total))
    sqrt_total = math.sqrt(total + 1)
    q = np.zeros(len(n))
    visited = n > 0
    q[visited] = root.child_w[visited] / n[visited]
    best_score = q[best] + c * root.priors[best] * sqrt_total / (1 + n[best])
    pruned = n.copy()
    for i in np.flatnonzero(visited):
        if i == best:
            continue
        gap = best_score - q[i]
        if gap <= 0:
            continue                       # son score PUCT égale déjà celui du meilleur : rien de superflu
        needed = math.ceil(c * root.priors[i] * sqrt_total / gap - 1)
        pruned[i] = min(n[i], max(needed, 0))
        if pruned[i] <= 1:
            pruned[i] = 0
    return pruned


def search(board: chess.Board, cfg: SearchConfig, net, add_noise: bool = False, temperature: float = 0.0,
           rng=np.random, root: MCTSNode = None, num_simulations: int = None, prune: bool = False):
    """
    Générateur de recherche MCTS depuis `board` (non modifié). Voir le docstring du module.
    - `net` : identifiant du réseau, recopié tel quel dans les demandes d'évaluation.
    - `rng` : source d'aléa (bruit de Dirichlet, tirage du coup) ; np.random par défaut.
    - `root` : sous-arbre à réutiliser (racine = position `board`), ou None pour un arbre neuf.
      Les visites déjà présentes comptent dans `num_simulations` (au moins 1 nouvelle simulation).
    - `num_simulations` : remplace cfg.num_simulations pour cette recherche (recherches rapides du self-play).
    - `prune` : pi est calculée sur les visites élaguées (prune_policy) ; le coup est choisi sur les visites brutes.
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
            turn = bool(compact[12])   # coups encodés du point de vue du joueur au trait
            action_map = {move_to_action(m, turn): m for m in legal}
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
        sims_target = max(1, (num_simulations or cfg.num_simulations) - int(root.child_n.sum()))
    else:
        root = MCTSNode()
        root_key, root_compact = encode_position(work)
        yield from evaluate([(root_key, root_compact, list(work.generate_legal_moves()))])
        _expand(root, cache[root_key], cfg, add_noise, rng)
        sims_target = num_simulations or cfg.num_simulations

    if not root.moves:
        return SearchResult(None, policy, root, 0.0)

    # Racine en self-play (bruit actif) : pas de réduction, pour que le bruit puisse faire explorer
    root_fpu = 0.0 if (add_noise and cfg.fpu_reduction is not None) else cfg.fpu_reduction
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
                node = _select_child(node, cfg, root_fpu if node is root else cfg.fpu_reduction)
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

            tv, legal = _leaf_status(work, cfg.twofold_draw)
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
    target = prune_policy(root, cfg) if prune else visits
    if target.sum() <= 0:
        target = visits
    policy[root.actions] = target
    total = target.sum()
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
