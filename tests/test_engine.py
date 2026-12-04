"""
Tests du moteur (engine/) : identité au bit près avec l'ancien code (tests/reference_mcts.py)
quand les options qui changent l'algorithme (réutilisation d'arbre, abandon) sont désactivées.
"""
import math
import random
import chess
import numpy as np
import pytest
import torch
from agent import MCTSAgent, RandomAgent
from environment import ChessEnvironment, material_diff_pawns
from environment.board_encoder import board_to_tensor, encode_position, decode_compact
from models import ChessNet
from training import ReplayBuffer, Trainer
from tests.reference_mcts import ReferenceMCTSAgent, ref_board_to_tensor


def tiny_net(seed=0):
    torch.manual_seed(seed)
    return ChessNet(num_blocks=1, hidden_dim=16).eval()


def random_boards(n_games=40, seed=0, max_plies=150):
    rng = random.Random(seed)
    boards = []
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(rng.randint(0, max_plies)):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over(claim_draw=True):
                break
            b.push(rng.choice(moves))
            boards.append(b.copy())
    return boards


# ----------------------------------------------------------------------------
# Encodage
# ----------------------------------------------------------------------------
def test_encoding_identical_to_reference():
    boards = random_boards() + [chess.Board(f) for f in (
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "8/8/8/3pP3/8/8/8/k6K w - d6 0 2",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")]
    for b in boards:
        assert np.array_equal(board_to_tensor(b), ref_board_to_tensor(b))
    compacts = np.stack([encode_position(b)[1] for b in boards])
    assert np.array_equal(decode_compact(compacts), np.stack([ref_board_to_tensor(b) for b in boards]))


def test_gpu_decoding_identical():
    from engine.gpu import decode_compact_torch
    boards = random_boards(10)
    compacts = np.stack([encode_position(b)[1] for b in boards])
    assert np.array_equal(decode_compact_torch(compacts, "cpu").numpy(), decode_compact(compacts))


def test_equal_keys_mean_equal_inputs_and_legal_moves():
    seen = {}
    for b in random_boards(60, seed=1):
        key, _ = encode_position(b)
        sig = (ref_board_to_tensor(b).tobytes(), sorted(m.uci() for m in b.legal_moves))
        assert seen.setdefault(key, sig) == sig


# ----------------------------------------------------------------------------
# Recherche et parties : identité avec l'ancien code
# ----------------------------------------------------------------------------
def test_search_identical_to_reference():
    net = tiny_net()
    ref = ReferenceMCTSAgent(model=net, device="cpu", num_simulations=48)
    new = MCTSAgent(model=net, device="cpu", num_simulations=48)
    for i, b in enumerate(random_boards(15, seed=2)[::7]):
        if not list(b.legal_moves):
            continue
        for temperature, noise in ((0.0, False), (1.0, True)):
            np.random.seed(i)
            m1, p1 = ref.get_action_and_policy(b, temperature=temperature, add_noise=noise)
            np.random.seed(i)
            m2, p2 = new.get_action_and_policy(b, temperature=temperature, add_noise=noise)
            assert m1 == m2 and np.array_equal(p1, p2)


def _reference_play_self_game(agent, env, buffer, max_steps, temperature_moves=30, random_opening=(2, 4)):
    """Spécification de Trainer.play_self_game (toutes les recherches complètes) : ouverture paire, puis MCTS."""
    env.reset()
    done, info = False, {}
    evens = [k for k in range(random_opening[0], random_opening[1] + 1) if k % 2 == 0]
    for _ in range(evens[0] if len(evens) == 1 else random.choice(evens)):
        legal_moves = env.get_legal_moves()
        if not legal_moves:
            break
        _, _, done, info = env.step(random.choice(legal_moves))
        if done:
            break
    steps, game_history = 0, []
    while not done and steps < max_steps:
        temperature = 1.0 if steps < temperature_moves else 0.0
        move, policy = agent.get_action_and_policy(env.board, temperature=temperature, add_noise=True)
        if move is None:
            break
        game_history.append((encode_position(env.board)[1], policy, env.board.turn))
        _, _, done, info = env.step(move)
        steps += 1
    result = info.get("result", "draw") if done else "max_steps"
    winner = chess.WHITE if result == "white_win" else chess.BLACK if result == "black_win" else None
    for st, pol, turn in game_history:
        if winner is not None:
            z = 1.0 if winner == turn else -1.0
        elif result == "max_steps" and env.use_material_rewards:
            z = math.tanh(0.2 * material_diff_pawns(env.board, turn))
        else:
            z = 0.0
        buffer.push(st, pol, z)
    return steps, result, len(game_history)


def test_selfplay_game_identical_to_reference():
    net = tiny_net(1)
    for seed in range(3):
        ref_buf, new_buf = ReplayBuffer(1000), ReplayBuffer(1000)
        random.seed(seed)
        np.random.seed(seed)
        out_ref = _reference_play_self_game(ReferenceMCTSAgent(model=net, device="cpu", num_simulations=12),
                                            ChessEnvironment(use_material_rewards=True), ref_buf, max_steps=40)
        random.seed(seed)
        np.random.seed(seed)
        trainer = Trainer(MCTSAgent(model=net, device="cpu", num_simulations=12))
        out_new = trainer.play_self_game(ChessEnvironment(use_material_rewards=True), new_buf, max_steps=40)
        assert out_ref == out_new
        for field in ("compacts", "pi_idx", "pi_prob", "zs"):
            assert np.array_equal(getattr(ref_buf, field), getattr(new_buf, field))


def test_match_identical_to_reference():
    from evaluate import play_game
    net_a, net_b = tiny_net(2), tiny_net(3)

    def ref_play_game(white, black, max_plies, opening):
        env = ChessEnvironment()
        env.reset()
        for m in opening:
            env.step(m)
        moves = []
        for _ in range(max_plies):
            player = white if env.board.turn == chess.WHITE else black
            move, _ = player.get_action_and_policy(env.board, temperature=0.0, add_noise=False)
            moves.append(move)
            _, _, done, _ = env.step(move)
            if done:
                break
        return moves

    opening = [chess.Move.from_uci(u) for u in ("e2e4", "c7c5")]
    ref_moves = ref_play_game(ReferenceMCTSAgent(model=net_a, device="cpu", num_simulations=16),
                              ReferenceMCTSAgent(model=net_b, device="cpu", num_simulations=16), 40, opening)
    a = MCTSAgent(model=net_a, device="cpu", num_simulations=16)
    b = MCTSAgent(model=net_b, device="cpu", num_simulations=16)
    from engine.games import match_game
    from engine.mcts import run_sync
    from training.trainer import sync_player, sync_evaluator
    played = []

    def recording(player):
        def p(board, temperature, add_noise, root, **_):
            res = yield from player(board, temperature, add_noise, root)
            played.append(res.move)
            return res
        return p
    run_sync(match_game(recording(sync_player(a)), recording(sync_player(b)), opening=opening, max_plies=40),
             sync_evaluator)
    assert played == ref_moves
    assert play_game(RandomAgent(seed=0), RandomAgent(seed=0), max_plies=10) in ("1-0", "0-1", "1/2-1/2")


def test_leaf_status_matches_get_outcome():
    """
    Détection de fin de partie du MCTS (une seule génération de coups) = get_outcome, plus,
    par défaut, la double répétition comptée nulle (twofold_draw=False : exactement get_outcome).
    """
    from engine.mcts import _leaf_status
    from environment import get_outcome
    boards = random_boards(80, seed=5, max_plies=300) + [chess.Board(f) for f in (
        "6k1/5ppp/8/8/8/8/8/R5K1 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "8/8/8/8/8/8/8/K6k w - - 0 1", "8/8/8/8/8/5k2/8/5K2 w - - 120 90")]
    b = chess.Board()
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        b.push_uci(m)
    boards.append(b)
    b2 = chess.Board()
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        b2.push_uci(m)
    boards.append(b2)                                     # double répétition seulement
    seen_terminal = seen_twofold = 0
    for board in boards:
        outcome = get_outcome(board)
        expected = None if outcome is None else (0.0 if outcome.winner is None else
                                                 (1.0 if outcome.winner != board.turn else -1.0))
        tv, legal = _leaf_status(board, twofold_draw=False)
        assert tv == expected and legal == list(board.legal_moves)
        tv2, _ = _leaf_status(board)
        if expected is None and board.is_repetition(2):
            assert tv2 == 0.0
            seen_twofold += 1
        else:
            assert tv2 == expected
        seen_terminal += outcome is not None
    assert seen_terminal >= 3 and seen_twofold >= 1


# ----------------------------------------------------------------------------
# Options qui changent l'algorithme, architecture, moteur parallèle
# ----------------------------------------------------------------------------
def test_tree_reuse_keeps_subtree_visits():
    from engine.mcts import SearchConfig, run_sync, search
    net = tiny_net(4)
    agent = MCTSAgent(model=net, device="cpu", num_simulations=64)
    cfg = SearchConfig(num_simulations=64)
    board = chess.Board()
    res = run_sync(search(board, cfg, "x", rng=np.random.RandomState(0)), lambda _n, items: agent.evaluate(net, items))
    sub = res.root.child(res.move)
    kept = int(sub.child_n.sum()) if sub is not None and sub.is_expanded else 0
    board.push(res.move)
    before = sub.child_n.copy() if kept else None
    res2 = run_sync(search(board, cfg, "x", rng=np.random.RandomState(0), root=sub),
                    lambda _n, items: agent.evaluate(net, items))
    assert int(res2.root.child_n.sum()) == max(64, kept + 1) or kept == 0
    if kept:
        assert res2.root is sub and np.all(res2.root.child_n >= before)


def test_resign_targets_and_calibrator():
    from engine.games import selfplay_game, compute_targets
    from engine.mcts import SearchResult, run_sync
    from engine.resign import ResignCalibrator

    def losing_white(board, temperature, add_noise, root, **_):   # les Blancs se croient perdus
        move = next(iter(board.legal_moves))
        pol = np.zeros(4672, dtype=np.float32)
        return SearchResult(move, pol, None, -0.99 if board.turn == chess.WHITE else 0.99)
        yield  # noqa
    rng = random.Random(0)
    out = run_sync(selfplay_game(ChessEnvironment(), losing_white, rng, max_steps=50, random_opening=(0, 0),
                                 resign={"threshold": -0.9, "consecutive": 3, "control": False}), None)
    assert out["result"] == "black_win_resign" and out["resigned"] and out["winner"] == chess.BLACK
    assert len(out["zs"]) == 5 and out["zs"][::2] == [-1.0] * 3 and out["zs"][1::2] == [1.0] * 2
    ctrl = run_sync(selfplay_game(ChessEnvironment(), losing_white, random.Random(0), max_steps=12, random_opening=(0, 0),
                                  resign={"threshold": -0.9, "consecutive": 3, "control": True}), None)
    assert not ctrl["resigned"] and ctrl["steps"] == 12 and ctrl["resign_w"][0] == -0.99
    assert compute_targets([(None, None, chess.WHITE)], "white_win_resign", chess.Board(), False) == [1.0]

    cal = ResignCalibrator(max_threshold=-0.8, min_games=10, min_resigners=5)
    assert cal.threshold() is None
    for i in range(40):   # les camps sous -0.9 perdent toujours ; ceux entre -0.9 et -0.8 gagnent parfois
        cal.add((-0.95, 0.5), chess.BLACK)
        cal.add((-0.85, 0.5), chess.WHITE if i % 2 else chess.BLACK)
    t = cal.threshold()
    assert t is not None and t <= -0.85 and cal.false_positive_rate(t)[0] <= 0.05
    cal2 = ResignCalibrator(max_threshold=-0.8, min_games=10, min_resigners=5)
    cal2.load_state_dict(cal.state_dict())
    assert cal2.threshold() == t


def test_architecture_inferred_on_load(tmp_path):
    from models import infer_arch, save_weights
    net = ChessNet(num_blocks=2, hidden_dim=24)
    assert infer_arch(net.state_dict()) == {"num_blocks": 2, "hidden_dim": 24}
    path = tmp_path / "small.pt"
    save_weights(net, str(path))
    agent = MCTSAgent(device="cpu", num_simulations=4)   # réseau par défaut (128 x 8)
    assert agent.load(str(path))
    assert agent.net.num_blocks == 2 and agent.net.hidden_dim == 24
    for a, b in zip(agent.net.state_dict().values(), net.state_dict().values()):
        assert torch.equal(a.cpu(), b)


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_match_identical_to_sequential(workers):
    """
    Matchs déterministes (température 0, sans bruit) : mêmes suites de coups en séquentiel (ancien code
    de référence) et avec le moteur parallèle (fp32, CPU), avec ou sans réutilisation d'arbre côté séquentiel.
    """
    from evaluate import play_match, make_opening
    from engine.parallel import ParallelRunner, match_spec, mcts_player_spec
    net_a, net_b = tiny_net(5), tiny_net(6)
    a = MCTSAgent(model=net_a, device="cpu", num_simulations=8, temperature=0.0)
    b = MCTSAgent(model=net_b, device="cpu", num_simulations=8, temperature=0.0)
    seq = play_match(a, b, 8, max_plies=30, rng=random.Random(1))
    rng = random.Random(3)
    openings = [make_opening(4, rng) for _ in range(8)]
    with ParallelRunner(workers=workers, parallel_games=8, seed=0, fp16=False, device="cpu") as runner:
        par = play_match(a, b, 8, max_plies=30, rng=random.Random(1), runner=runner)
        # Parties complètes : le moteur renvoie les mêmes résultats que l'ancien MCTS joué coup par coup
        specs = [match_spec(mcts_player_spec("A", a.search_config()), mcts_player_spec("B", b.search_config()),
                            o, max_plies=24) for o in openings]
        par_results = runner.run(specs, {"A": net_a, "B": net_b})
        vs_random = play_match(a, RandomAgent(), 2, max_plies=20, rng=random.Random(2), runner=runner)
    assert seq == par
    ref_a = ReferenceMCTSAgent(model=net_a, device="cpu", num_simulations=8)
    ref_b = ReferenceMCTSAgent(model=net_b, device="cpu", num_simulations=8)
    for o, res in zip(openings, par_results):
        env = ChessEnvironment()
        env.reset()
        for m in o:
            env.step(m)
        expected = "1/2-1/2"
        for _ in range(24):
            player = ref_a if env.board.turn == chess.WHITE else ref_b
            move, _ = player.get_action_and_policy(env.board, temperature=0.0, add_noise=False)
            _, _, done, info = env.step(move)
            if done:
                expected = {"white_win": "1-0", "black_win": "0-1"}.get(info["result"], "1/2-1/2")
                break
        assert res == expected
    assert vs_random["wins"] + vs_random["draws"] + vs_random["losses"] == 2


def test_progress_redirected_output_and_runner_callback():
    """Sortie non-terminal : lignes simples (sans retour chariot) ; le moteur rapporte jusqu'à total/total."""
    import io
    from engine.progress import Progress, format_duration
    from engine.parallel import ParallelRunner, RANDOM_PLAYER, match_spec
    out = io.StringIO()
    bar = Progress("Test", 4, extra=lambda d: f"run {d}/10", stream=out, interval=0.0)
    bar(1, 500)
    bar(3, 900)
    bar.close()
    lines = out.getvalue().splitlines()
    assert "\r" not in out.getvalue() and len(lines) == 3
    assert "1/4 parties" in lines[0] and "run 3/10" in lines[1] and "3/4 parties" in lines[-1]
    assert format_duration(45) == "45 s" and format_duration(750) == "12 min" and format_duration(7500) == "2 h 05"

    calls = []
    specs = [match_spec(RANDOM_PLAYER, RANDOM_PLAYER, (), max_plies=10) for _ in range(3)]
    with ParallelRunner(workers=1, parallel_games=3, seed=0, fp16=False, device="cpu") as runner:
        runner.run(specs, {}, progress=lambda done, evals=0: calls.append(done))
    assert calls and calls[-1] == 3 and calls == sorted(calls)
