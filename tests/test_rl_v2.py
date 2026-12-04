"""Boucle RL v2 : ouvertures paires, recherches complètes / rapides, élagage des cibles, SPRT, buffer sauvegardé."""
import random
import sys
import chess
import numpy as np
import pytest
import torch
from agent import MCTSAgent
from engine.games import opening_length, selfplay_game
from engine.mcts import MCTSNode, SearchConfig, prune_policy, run_sync
from engine.stats import elo_with_margin, format_elo, sprt_bounds, sprt_decision, sprt_llr
from environment import ChessEnvironment
from environment.board_encoder import NUM_ACTIONS, encode_position
from models import ChessNet
from training import ReplayBuffer
from training.trainer import sync_evaluator, sync_player


def tiny_agent(sims=4):
    torch.manual_seed(0)
    return MCTSAgent(model=ChessNet(num_blocks=1, hidden_dim=8), device="cpu", num_simulations=sims)


# ----------------------------------------------------------------------------
# Ouvertures
# ----------------------------------------------------------------------------
def test_opening_length_is_always_even():
    rng = random.Random(0)
    assert {opening_length(rng, (2, 4)) for _ in range(200)} == {2, 4}
    assert {opening_length(rng, (1, 5)) for _ in range(200)} == {2, 4}
    assert opening_length(rng, (0, 0)) == 0
    with pytest.raises(ValueError):
        opening_length(rng, (3, 3))


# ----------------------------------------------------------------------------
# Recherches complètes / rapides (KataGo)
# ----------------------------------------------------------------------------
def test_only_full_searches_are_recorded():
    calls = []
    base = sync_player(tiny_agent())

    def spy(board, temperature, add_noise, root, sims=None, prune=False):
        calls.append((add_noise, sims, prune))
        return (yield from base(board, temperature, add_noise, root, sims=sims, prune=prune))

    random.seed(1)
    np.random.seed(1)
    rec = run_sync(selfplay_game(ChessEnvironment(), spy, random, max_steps=40, random_opening=(0, 0),
                                 full_fraction=0.25, fast_simulations=2, prune=True), sync_evaluator)
    full = [c for c in calls if c[0]]
    fast = [c for c in calls if not c[0]]
    assert rec["steps"] == len(calls) and len(rec["states"]) == len(full) > 0 and len(fast) > 0
    assert all(c == (True, None, True) for c in full)          # complète : bruit, simulations normales, élagage
    assert all(c == (False, 2, False) for c in fast)           # rapide : sans bruit, 2 simulations, non élaguée


def test_fast_search_uses_its_own_simulation_count():
    agent = tiny_agent(sims=40)
    res = run_sync(agent.search(chess.Board(), temperature=0.0, num_simulations=5), agent.evaluate)
    assert int(res.root.child_n.sum()) == 5


# ----------------------------------------------------------------------------
# Élagage des cibles de policy
# ----------------------------------------------------------------------------
def make_root(priors, visits, q):
    root = MCTSNode()
    root.is_expanded = True
    root.moves = [chess.Move.from_uci(u) for u in ("e2e4", "d2d4", "g1f3", "a2a3")][:len(priors)]
    root.priors = np.array(priors, dtype=np.float64)
    root.child_n = np.array(visits, dtype=np.int64)
    root.child_w = np.array(q, dtype=np.float64) * root.child_n
    return root


def test_prune_policy_keeps_best_and_removes_exploration_visits():
    cfg = SearchConfig()
    # a2a3 : prior gonflé par le bruit, mauvais Q -> ses visites d'exploration sont retirées
    root = make_root([0.3, 0.2, 0.1, 0.4], [120, 40, 10, 30], [0.2, 0.15, 0.1, -0.5])
    pruned = prune_policy(root, cfg)
    assert pruned[0] == 120                                     # le meilleur coup garde tout
    assert np.all(pruned <= root.child_n) and np.all(pruned >= 0)
    assert pruned[3] < 30                                       # visites d'exploration retirées


def test_prune_policy_is_identity_when_visits_are_justified():
    cfg = SearchConfig()
    root = make_root([0.5, 0.5], [50, 50], [0.1, 0.1])
    assert np.array_equal(prune_policy(root, cfg), root.child_n.astype(float))


def test_pruned_policy_used_as_target_but_move_from_raw_visits():
    agent = tiny_agent(sims=30)
    np.random.seed(0)
    res = run_sync(agent.search(chess.Board(), temperature=0.0, add_noise=True, prune=True), agent.evaluate)
    assert np.isclose(res.policy.sum(), 1.0)
    assert np.count_nonzero(res.policy) <= np.count_nonzero(res.root.child_n)
    assert res.move == res.root.moves[int(np.argmax(res.root.child_n))]


# ----------------------------------------------------------------------------
# Statistiques : Elo et SPRT
# ----------------------------------------------------------------------------
def test_elo_with_margin():
    elo, margin = elo_with_margin(30, 40, 30)
    assert abs(elo) < 1e-9 and 30 < margin < 70
    e1, _ = elo_with_margin(60, 20, 20)
    e2, _ = elo_with_margin(20, 20, 60)
    assert e1 > 100 and abs(e1 + e2) < 1e-9
    assert elo_with_margin(10, 0, 0) == (None, None) and "hors échelle" in format_elo(10, 0, 0)


def test_sprt_decisions():
    lower, upper = sprt_bounds(0.1, 0.1)
    assert abs(lower + 2.1972) < 1e-3 and abs(upper - 2.1972) < 1e-3
    # Jeu égal sur beaucoup de parties : on conclut « pas meilleur »
    assert sprt_decision(300, 168, 300, 0, 25, 0.1, 0.1) == "H0"
    assert sprt_decision(100, 56, 100, 0, 25, 0.1, 0.1) is None
    # Nettement meilleur : on conclut « meilleur » rapidement
    assert sprt_decision(40, 16, 8, 0, 25, 0.1, 0.1) == "H1"
    # Trop peu de parties : on continue
    assert sprt_decision(5, 6, 5, 0, 25, 0.1, 0.1) is None
    assert sprt_llr(50, 0, 50, 0, 25) < 0 < sprt_llr(60, 0, 40, 0, 25)


# ----------------------------------------------------------------------------
# Replay buffer
# ----------------------------------------------------------------------------
def test_buffer_wraps_saves_and_reloads():
    boards = [chess.Board()]
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]:
        b = boards[-1].copy()
        b.push_uci(uci)
        boards.append(b)
    buf = ReplayBuffer(capacity=4)
    for i, b in enumerate(boards):                   # 6 positions dans 4 places : les 2 plus anciennes sortent
        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        pi[[i, 100 + i]] = [0.25, 0.75]
        buf.push(encode_position(b)[1], pi, float(i))
    assert len(buf) == 4
    state = buf.state_dict()
    assert state["zs"].tolist() == [2.0, 3.0, 4.0, 5.0]          # ordre d'arrivée
    other = ReplayBuffer(capacity=10)
    other.load_state_dict(state)
    assert len(other) == 4 and other.zs[:4].tolist() == [2.0, 3.0, 4.0, 5.0]
    random.seed(0)
    states, pis, zs = other.sample(4, "cpu")
    assert states.shape == (4, 22, 8, 8) and torch.allclose(pis.sum(1), torch.ones(4), atol=1e-3)


def test_buffer_truncates_very_wide_policies():
    buf = ReplayBuffer(capacity=2, max_moves=3)
    buf.push_sparse(encode_position(chess.Board())[1], np.array([1, 2, 3, 4]), np.array([0.1, 0.2, 0.3, 0.4]), 0.0)
    assert buf.truncated == 1
    kept = buf.pi_idx[0][buf.pi_idx[0] >= 0].tolist()
    assert sorted(kept) == [2, 3, 4] and abs(buf.pi_prob[0].astype(np.float32).sum() - 1) < 1e-3


# ----------------------------------------------------------------------------
# train.py : reprise
# ----------------------------------------------------------------------------
def test_resume_without_any_file_is_an_error(tmp_path, monkeypatch):
    import train
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", "--save_path", str(tmp_path / "none.pt")])
    with pytest.raises(SystemExit):
        train.parse_args()


def test_checkpoint_keeps_buffer_and_base_lr(tmp_path, monkeypatch):
    import train
    monkeypatch.chdir(tmp_path)
    common = ["--games_per_iteration", "2", "--max_steps", "6", "--batch_size", "4", "--num_simulations", "2",
              "--eval_every", "0", "--blocks", "1", "--channels", "8", "--workers", "0", "--no-resign",
              "--full_search_fraction", "1", "--save_path", str(tmp_path / "rl.pt"), "--seed", "0", "--no-strength_eval"]
    monkeypatch.setattr(sys, "argv", ["train.py", "--num_games", "2", "--lr", "3e-3", *common])
    train.main()
    ckpt = torch.load(tmp_path / "rl.ckpt", weights_only=True)
    assert len(ckpt["buffer"]["zs"]) > 0 and ckpt["base_lr"] == 3e-3
    n_before = len(ckpt["buffer"]["zs"])
    # --num_games est le total du run : relancer avec 2 alors que 2 parties sont jouées est refusé
    monkeypatch.setattr(sys, "argv", ["train.py", "--num_games", "2", "--resume", *common])
    with pytest.raises(SystemExit):
        train.main()
    monkeypatch.setattr(sys, "argv", ["train.py", "--num_games", "4", "--resume", *common])
    train.main()
    ckpt = torch.load(tmp_path / "rl.ckpt", weights_only=True)
    assert len(ckpt["buffer"]["zs"]) > n_before and ckpt["base_lr"] == 3e-3 and ckpt["episode"] == 4
    assert not (tmp_path / "rl.ckpt.tmp").exists() and not (tmp_path / "rl.pt.tmp").exists()
