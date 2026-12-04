import chess
import numpy as np
import torch
import torch.nn as nn
from agent import MCTSAgent
from environment.board_encoder import NUM_ACTIONS, move_to_action

PAWN_VALUES = [1, 3, 3, 5, 9, 0]


class MaterialOracle(nn.Module):
    """
    Faux réseau : policy uniforme (logits nuls) et valeur = tanh(0.3 * matériel)
    du point de vue du joueur au trait (plans 0-5 : mes pièces, 6-11 : pièces adverses).
    """
    def __init__(self, value_scale: float = 0.3):
        super().__init__()
        self.value_scale = value_scale

    def forward(self, x):
        x_np = x.detach().cpu().numpy()
        values = []
        for t in x_np:
            mine = sum(PAWN_VALUES[i] * t[i].sum() for i in range(6))
            theirs = sum(PAWN_VALUES[i] * t[6 + i].sum() for i in range(6))
            values.append(np.tanh(self.value_scale * (mine - theirs)))
        logits = torch.zeros(len(x_np), NUM_ACTIONS)
        return logits, torch.tensor(np.array(values), dtype=torch.float32).unsqueeze(1)


class ZeroOracle(nn.Module):
    """Policy uniforme, valeur nulle."""
    def forward(self, x):
        return torch.zeros(x.shape[0], NUM_ACTIONS), torch.zeros(x.shape[0], 1)


def make_agent(model, sims, **kwargs):
    return MCTSAgent(model=model, device="cpu", num_simulations=sims, temperature=0.0, **kwargs)


def test_mcts_captures_hanging_queen():
    # Dame noire en prise sur d5 par le pion e4 (A1 : signe de la valeur aux feuilles)
    board = chess.Board("rnb1kbnr/pppp1ppp/8/3q4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
    np.random.seed(0)
    move, policy = make_agent(MaterialOracle(), 200).get_action_and_policy(board, temperature=0.0)
    assert move == chess.Move.from_uci("e4d5")
    assert policy[move_to_action(move, board.turn)] == policy.max()


def test_mcts_finds_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    move, _ = make_agent(ZeroOracle(), 200).get_action_and_policy(board, temperature=0.0)
    assert move == chess.Move.from_uci("a1a8")


def test_mcts_black_side_sign():
    # Même test côté Noirs : la dame blanche en d4 est en prise par le pion e5
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3Q4/8/PPP1PPPP/RNB1KBNR b KQkq - 0 3")
    move, _ = make_agent(MaterialOracle(), 200).get_action_and_policy(board, temperature=0.0)
    assert move == chess.Move.from_uci("e5d4")


def test_mcts_batches_explore_distinct_leaves():
    # A2 : avec virtual loss (et sans FPU réduite), 40 simulations par lots de 8 couvrent les 20 coups initiaux
    board = chess.Board()
    agent = make_agent(ZeroOracle(), 40, fpu_reduction=0.0)
    _, policy = agent.get_action_and_policy(board, temperature=0.0)
    assert np.count_nonzero(policy) == 20
    assert np.isclose(policy.sum(), 1.0)


def test_mcts_visit_count_matches_simulations():
    board = chess.Board()
    agent = make_agent(ZeroOracle(), 37)
    _, policy = agent.get_action_and_policy(board, temperature=0.0)
    # pi = visites / total ; total = num_simulations -> chaque entrée est un multiple de 1/37
    counts = np.round(policy * 37)
    assert counts.sum() == 37
    assert np.allclose(counts / 37, policy, atol=1e-6)


def test_mcts_no_legal_moves():
    board = chess.Board("7k/5QQ1/8/8/8/8/8/K7 b - - 0 1")  # pat ou mat : aucun coup légal
    assert not any(board.legal_moves)
    move, policy = make_agent(ZeroOracle(), 10).get_action_and_policy(board)
    assert move is None
    assert policy.sum() == 0



def test_exploration_coefficient_grows_with_visits():
    from engine.mcts import SearchConfig, exploration_coefficient, LEGACY_SEARCH
    cfg = SearchConfig()
    assert abs(exploration_coefficient(cfg, 0) - cfg.c_puct) < 1e-3
    assert exploration_coefficient(cfg, 20000) > exploration_coefficient(cfg, 800) > cfg.c_puct
    legacy = SearchConfig(**LEGACY_SEARCH)
    assert exploration_coefficient(legacy, 10 ** 6) == 1.41


def test_fpu_reduction_in_a_losing_position():
    """
    Position perdante (valeur du réseau -0.8) : le coup principal, déjà visité, vaut -0.7.
    Ancien comportement (fpu None) : un coup jamais visité vaut 0 et passe devant (la recherche se disperse) ;
    avec la FPU réduite, il vaut Q du nœud - 0.3 * sqrt(0.9) et le coup principal est approfondi.
    """
    from engine.mcts import MCTSNode, SearchConfig, _select_child
    node = MCTSNode()
    node.is_expanded = True
    node.nn_value = -0.8
    node.moves = [chess.Move.from_uci(u) for u in ("e2e4", "a2a3", "h2h3")]
    node.priors = np.array([0.9, 0.05, 0.05])
    node.child_n = np.array([10, 0, 0])
    node.child_w = np.array([-7.0, 0.0, 0.0])
    cfg = SearchConfig()
    assert _select_child(node, cfg, None).move.uci() == "a2a3"
    assert _select_child(node, cfg, 0.3).move.uci() == "e2e4"


def test_twofold_repetition_is_a_draw_in_the_tree():
    """Blancs nettement gagnants : avec la double répétition nulle, la recherche évite de répéter la position."""
    board = chess.Board("6k1/8/8/8/8/8/8/1Q4K1 w - - 0 1")
    for uci in ["g1h2", "g8h8", "h2g1", "h8g8"]:
        board.push_uci(uci)
    agent = make_agent(MaterialOracle(), 300)
    move, _ = agent.get_action_and_policy(board, temperature=0.0)
    after = board.copy()
    after.push(move)
    assert not after.is_repetition(2)
