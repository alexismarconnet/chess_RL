"""Encodage v2 : plateau vu du joueur au trait, roque complet, coups 8x8x73."""
import random
import chess
import numpy as np
from environment.board_encoder import (
    NUM_ACTIONS, NUM_MOVE_PLANES, board_to_tensor, decode_compact, encode_position, move_to_action, action_to_move,
    get_legal_action_mask, legal_action_map,
)


def random_positions(n_games=60, seed=0, max_plies=160):
    rng = random.Random(seed)
    boards = []
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(rng.randint(0, max_plies)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
            boards.append(b.copy())
    return boards


SPECIAL_FENS = [
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
    "8/8/8/3pP3/8/8/8/k6K w - d6 0 2",
    "k7/8/8/8/3Pp3/8/8/7K b - d3 0 2",
    "1n1n4/2P5/8/8/8/8/8/K6k w - - 0 1",
    "k7/8/8/8/8/8/2p5/1N1N3K b - - 0 1",
]


def mirrored_pair(board: chess.Board):
    """Position et son miroir couleurs inversées, reconstruites depuis le FEN (sans historique)."""
    b = chess.Board(board.fen())
    return b, b.mirror()


def test_mirrored_positions_have_the_same_tensor():
    """Le point clé du v2 : une position et son miroir (couleurs inversées) sont vues pareil, sauf la couleur."""
    for board in random_positions() + [chess.Board(f) for f in SPECIAL_FENS]:
        a, b = mirrored_pair(board)
        ta, tb = board_to_tensor(a), board_to_tensor(b)
        assert ta[12].max() != tb[12].max()                  # plan couleur : seule différence
        ta[12] = tb[12] = 0
        assert np.array_equal(ta, tb), board.fen()


def test_mirrored_moves_have_the_same_action():
    for board in random_positions(30) + [chess.Board(f) for f in SPECIAL_FENS]:
        a, b = mirrored_pair(board)
        for m in a.legal_moves:
            mm = chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)
            assert move_to_action(m, a.turn) == move_to_action(mm, b.turn)


def test_planes_content():
    t = board_to_tensor(chess.Board())
    assert t[0, 1].sum() == 8 and t[6, 6].sum() == 8                  # mes pions rangée 2, pions adverses rangée 7
    assert t[12].max() == 0 and t[13:17].min() == 1 and t[21].min() == 1
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1")           # Noirs au trait
    t = board_to_tensor(board)
    assert t[12].min() == 1
    assert t[13].max() == 0 and t[14].min() == 1                       # moi (Noirs) : grand roque seulement
    assert t[15].min() == 1 and t[16].max() == 0                       # adversaire (Blancs) : petit roque seulement
    assert t[5, 0, 4] == 1 and t[11, 7, 4] == 1                        # mon roi en bas, roi adverse en haut


def test_en_passant_counters_and_repetitions():
    board = chess.Board()
    for uci in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(uci)
    t = board_to_tensor(board)
    assert t[17, 5, 3] == 1.0 and t[17].sum() == 1.0                   # case d6 (Blancs au trait)
    assert np.isclose(t[18, 0, 0], board.halfmove_clock / 100)
    assert t[19].sum() == 0 and t[20].sum() == 0

    board = chess.Board()
    for _ in range(2):
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
            board.push_uci(uci)
        t = board_to_tensor(board)
    assert t[19].min() == 1.0 and t[20].min() == 1.0                   # position vue 2 fois avant
    assert encode_position(board)[1][16] == 2
    assert board_to_tensor(chess.Board())[17].sum() == 0


def test_compact_roundtrip_matches_tensor():
    boards = random_positions(20) + [chess.Board(f) for f in SPECIAL_FENS]
    compacts = np.stack([encode_position(b)[1] for b in boards])
    assert np.array_equal(decode_compact(compacts), np.stack([board_to_tensor(b) for b in boards]))


def test_actions_are_a_bijection_on_legal_moves():
    for board in random_positions(150, seed=1234, max_plies=200) + [chess.Board(f) for f in SPECIAL_FENS]:
        amap = legal_action_map(board)
        assert len(amap) == board.legal_moves.count()
        for act, m in amap.items():
            assert 0 <= act < NUM_ACTIONS
            assert action_to_move(act, board) == m
        assert get_legal_action_mask(board).sum() == len(amap)


def test_underpromotions_are_distinct_for_both_colors():
    for fen in ("1n1n4/2P5/8/8/8/8/8/K6k w - - 0 1", "k7/8/8/8/8/8/2p5/1N1N3K b - - 0 1"):
        board = chess.Board(fen)
        legal = list(board.legal_moves)
        assert len(legal) == 15 and len(legal_action_map(board)) == 15


def test_all_move_planes_are_reachable():
    """Les 73 plans de coups correspondent tous à des coups réels (pièces seules sur l'échiquier)."""
    planes = set()
    for sq in chess.SQUARES:
        for piece in (chess.QUEEN, chess.KNIGHT):
            board = chess.Board(None)
            board.set_piece_at(sq, chess.Piece(piece, chess.WHITE))
            for m in board.generate_pseudo_legal_moves():
                planes.add(move_to_action(m, chess.WHITE) // 64)
    for file in range(8):
        board = chess.Board(None)
        board.set_piece_at(chess.square(file, 6), chess.Piece(chess.PAWN, chess.WHITE))
        for df in (-1, 1):
            if 0 <= file + df < 8:
                board.set_piece_at(chess.square(file + df, 7), chess.Piece(chess.ROOK, chess.BLACK))
        for m in board.generate_pseudo_legal_moves():
            planes.add(move_to_action(m, chess.WHITE) // 64)
    assert planes == set(range(NUM_MOVE_PLANES))


def test_action_to_move_returns_none_for_unknown_action():
    assert action_to_move(0, chess.Board()) is None   # plan 0 (nord, 1 case) depuis a1 : tour bloquée
