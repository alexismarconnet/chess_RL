"""Tests de evaluate_elo.py : calcul de l'Elo, et parties contre un moteur UCI (faux moteur, Stockfish si présent)."""
import os
import random
import shutil
import sys
import pytest
import torch
from agent import MCTSAgent
from models import ChessNet
from evaluate_elo import elo_from_score, estimate_elo, play_levels, suggest_levels

FAKE_ENGINE = [sys.executable, os.path.join(os.path.dirname(__file__), "fake_uci_engine.py")]


def tiny_agent():
    torch.manual_seed(0)
    return MCTSAgent(model=ChessNet(num_blocks=1, hidden_dim=16), device="cpu", num_simulations=4, temperature=0.0)


def test_elo_math():
    assert abs(elo_from_score(0.75) - 190.85) < 0.1 and abs(elo_from_score(0.5)) < 1e-9
    elo, margin = estimate_elo([(1500, 50, 100)])
    assert abs(elo - 1500) < 0.5
    # Résultats symétriques autour de 1800
    elo, _ = estimate_elo([(1600, 75, 100), (2000, 25, 100)])
    assert abs(elo - 1800) < 0.5
    # La marge diminue en 1/sqrt(n)
    _, m100 = estimate_elo([(1500, 50, 100)])
    _, m400 = estimate_elo([(1500, 200, 400)])
    assert abs(m100 / m400 - 2.0) < 1e-6 and 60 < m100 < 75   # ≈ ±68 Elo pour 100 parties
    # Un seul niveau : l'estimation retombe sur l'Elo impliqué par le score
    elo, _ = estimate_elo([(1500, 75, 100)])
    assert abs(elo - (1500 + elo_from_score(0.75))) < 0.5
    assert estimate_elo([(1500, 0, 10)]) == (None, None) and estimate_elo([(1500, 10, 10)]) == (None, None)
    assert suggest_levels({1400: (10, 0, 0), 1800: (19, 1, 0)}, 1320, 3190) == [2000, 2300, 2600]
    assert suggest_levels({1400: (5, 0, 5)}, 1320, 3190) is None


def _check_play_levels(engine_cmd, runner):
    tally = play_levels(tiny_agent(), engine_cmd, [1400, 2000], 2, 0.01, runner, max_plies=16,
                        rng=random.Random(0))
    assert set(tally) == {1400, 2000} and all(sum(t) == 2 for t in tally.values())


def test_play_levels_fake_engine_parallel_and_sequential():
    from engine.parallel import ParallelRunner, SequentialRunner
    from engine.uci import close_engines
    with ParallelRunner(workers=2, parallel_games=4, seed=0, fp16=False, device="cpu") as runner:
        _check_play_levels(FAKE_ENGINE, runner)
    try:
        _check_play_levels(FAKE_ENGINE, SequentialRunner(device="cpu"))
    finally:
        close_engines()


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="Stockfish non installé")
def test_play_levels_real_stockfish():
    from engine.parallel import SequentialRunner
    from engine.uci import close_engines, engine_info
    _, lo, _ = engine_info(shutil.which("stockfish"))
    try:
        tally = play_levels(tiny_agent(), shutil.which("stockfish"), [lo], 2, 0.01, SequentialRunner(device="cpu"),
                            max_plies=16, rng=random.Random(0))
    finally:
        close_engines()
    assert sum(tally[lo]) == 2
