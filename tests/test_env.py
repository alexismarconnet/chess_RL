import chess
import numpy as np
import pytest
from environment import ChessEnvironment, material_diff_pawns, get_outcome
from environment.board_encoder import NUM_PLANES, NUM_ACTIONS, board_to_tensor


def test_environment_initialization():
    env = ChessEnvironment()
    state = env.reset()
    assert isinstance(state, np.ndarray)
    assert state.shape == (NUM_PLANES, 8, 8)
    assert state.dtype == np.float32


def test_legal_mask():
    env = ChessEnvironment()
    mask = env.get_legal_mask()
    assert mask.shape == (NUM_ACTIONS,)
    assert mask.dtype == np.float32
    assert np.sum(mask) == 20  # 20 coups légaux au départ


def test_board_encoder_color_channel():
    assert np.all(board_to_tensor(chess.Board())[12] == 0.0)          # Blancs au trait
    board = chess.Board()
    board.push_uci("e2e4")
    assert np.all(board_to_tensor(board)[12] == 1.0)                  # Noirs au trait


def test_environment_step():
    env = ChessEnvironment()
    env.reset()
    move = env.get_legal_moves()[0]
    next_state, reward, done, info = env.step(move)
    assert next_state.shape == (NUM_PLANES, 8, 8)
    assert reward == 0.0  # pas de shaping par défaut
    assert done is False
    assert info == {}


def test_checkmate_reward_is_from_movers_perspective():
    env = ChessEnvironment()
    env.reset()
    for uci in ["f2f3", "e7e5", "g2g4"]:
        env.step(chess.Move.from_uci(uci))
    _, reward, done, info = env.step(chess.Move.from_uci("d8h4"))  # mat par les Noirs
    assert done
    assert reward == 1.0
    assert info["result"] == "black_win"


def test_threefold_repetition_ends_game_on_actual_third_occurrence():
    env = ChessEnvironment()
    env.reset()
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    for i, uci in enumerate(moves, start=1):
        _, reward, done, info = env.step(chess.Move.from_uci(uci))
        if i < len(moves):
            # Au 7e demi-coup, les Noirs POURRAIENT répéter (Cg8) : la partie doit continuer
            assert not done, f"Partie terminée trop tôt au demi-coup {i}"
    assert done
    assert info["result"] == "draw_repetition"
    assert reward == 0.0


def test_possible_repetition_is_not_game_over():
    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        board.push_uci(uci)
    assert board.can_claim_threefold_repetition()      # python-chess autoriserait la réclamation
    assert get_outcome(board) is None                  # mais la répétition n'a pas eu lieu


def test_fifty_move_rule_ends_game():
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 99 80")
    board.push_uci("a1a2")                              # 100e demi-coup sans prise ni pion
    assert get_outcome(board).termination == chess.Termination.FIFTY_MOVES


def test_step_after_game_over_raises():
    env = ChessEnvironment()
    env.reset()
    for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        env.step(chess.Move.from_uci(uci))
    with pytest.raises(ValueError):
        env.step(chess.Move.from_uci("a2a3"))


def test_illegal_move_raises():
    env = ChessEnvironment()
    env.reset()
    with pytest.raises(ValueError):
        env.step(chess.Move.from_uci("e2e5"))
    with pytest.raises(ValueError):
        env.step(4200)  # indice sans coup légal correspondant


def test_capture_shaping_is_positive_for_capturer_of_either_color():
    env = ChessEnvironment(use_material_rewards=True)
    env.reset()
    env.step(chess.Move.from_uci("e2e4"))
    env.step(chess.Move.from_uci("d7d5"))
    _, r_white, _, _ = env.step(chess.Move.from_uci("e4d5"))   # les Blancs prennent un pion
    _, r_black, _, _ = env.step(chess.Move.from_uci("d8d5"))   # les Noirs reprennent
    assert r_white > 0 and r_black > 0
    assert np.isclose(r_white, 0.01 - 0.001)


def test_material_diff_pawns():
    board = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert material_diff_pawns(board, chess.WHITE) == 9.0
    assert material_diff_pawns(board, chess.BLACK) == -9.0
