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
    du point de vue du joueur au trait (canal 12 = 1 si les Blancs ont le trait).
    """
    def __init__(self, value_scale: float = 0.3):
        super().__init__()
        self.value_scale = value_scale

    def forward(self, x):
        x_np = x.detach().cpu().numpy()
        values = []
        for t in x_np:
            white = sum(PAWN_VALUES[i] * t[i].sum() for i in range(6))
            black = sum(PAWN_VALUES[i] * t[6 + i].sum() for i in range(6))
            stm = 1.0 if t[12, 0, 0] > 0.5 else -1.0
            values.append(np.tanh(self.value_scale * (white - black) * stm))
        logits = torch.zeros(len(x_np), NUM_ACTIONS)
        return logits, torch.tensor(np.array(values), dtype=torch.float32).unsqueeze(1)


class ZeroOracle(nn.Module):
    """Policy uniforme, valeur nulle."""
    def forward(self, x):
        return torch.zeros(x.shape[0], NUM_ACTIONS), torch.zeros(x.shape[0], 1)


def make_agent(model, sims):
    return MCTSAgent(model=model, device="cpu", num_simulations=sims, temperature=0.0)


def test_mcts_captures_hanging_queen():
    # Dame noire en prise sur d5 par le pion e4 (A1 : signe de la valeur aux feuilles)
    board = chess.Board("rnb1kbnr/pppp1ppp/8/3q4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
    np.random.seed(0)
    move, policy = make_agent(MaterialOracle(), 200).get_action_and_policy(board, temperature=0.0)
    assert move == chess.Move.from_uci("e4d5")
    assert policy[move_to_action(move)] == policy.max()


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
    # A2 : avec virtual loss, 40 simulations par lots de 8 couvrent les 20 coups initiaux
    board = chess.Board()
    agent = make_agent(ZeroOracle(), 40)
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

