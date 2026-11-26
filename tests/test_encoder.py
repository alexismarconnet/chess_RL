import random
import chess
import numpy as np
from environment.board_encoder import (
    NUM_ACTIONS, board_to_tensor, move_to_action, action_to_move, get_legal_action_mask, legal_action_map,
)


def test_underpromotions_are_distinct():
    # Pion c7 : poussée c8 + prises b8 et d8, chacune en 4 pièces = 12 promotions
    board = chess.Board("1n1n4/2P5/8/8/8/8/8/K6k w - - 0 1")
    legal = list(board.legal_moves)
    actions = [move_to_action(m) for m in legal]
    assert len(legal) == 15
    assert len(set(actions)) == len(legal)
    assert get_legal_action_mask(board).sum() == len(legal)
    for m in legal:
        assert action_to_move(move_to_action(m), board) == m


def test_black_underpromotions_are_distinct():
    board = chess.Board("k7/8/8/8/8/8/2p5/1N1N3K b - - 0 1")
    legal = list(board.legal_moves)
    actions = {move_to_action(m) for m in legal}
    assert len(actions) == len(legal)


def test_action_to_move_returns_none_for_unknown_action():
    board = chess.Board()
    assert action_to_move(0, board) is None  # a1a1 n'est pas un coup


def test_random_games_roundtrip():
    rng = random.Random(1234)
    for _ in range(200):
        board = chess.Board()
        for _ in range(200):
            legal = list(board.legal_moves)
            if not legal:
                break
            amap = legal_action_map(board)
            assert len(amap) == len(legal)
            for act, m in amap.items():
                assert 0 <= act < NUM_ACTIONS
                assert move_to_action(m) == act
            board.push(rng.choice(legal))


def test_en_passant_and_counters_planes():
    board = chess.Board()
    for uci in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(uci)
    t = board_to_tensor(board)
    assert t[14, 5, 3] == 1.0 and t[14].sum() == 1.0          # case d6, prise en passant légale
    assert np.isclose(t[15, 0, 0], board.halfmove_clock / 100)
    assert t[16].sum() == 0

    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(uci)
    assert board_to_tensor(board)[16].min() == 1.0              # position déjà vue
    assert board_to_tensor(chess.Board())[14].sum() == 0
