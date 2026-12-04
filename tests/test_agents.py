import random
import chess
import numpy as np
from agent import RandomAgent, GreedyAgent, EpsilonGreedyAgent, UCBAgent, MCTSAgent
from models import ChessNet
from environment.board_encoder import encode_position
from training import ReplayBuffer, Trainer
from environment import ChessEnvironment
from environment.board_encoder import NUM_ACTIONS
from evaluate import play_match


def small_net():
    return ChessNet(num_blocks=1, hidden_dim=16)


def test_agents_selection():
    board = chess.Board()
    agents = [
        ("Random", RandomAgent(seed=0)),
        ("Greedy", GreedyAgent(model=small_net())),
        ("Epsilon-Greedy", EpsilonGreedyAgent(epsilon=0.2, model=small_net())),
        ("UCB", UCBAgent(c_param=1.41, model=small_net())),
        ("MCTS (temp=1.0)", MCTSAgent(num_simulations=5, temperature=1.0, model=small_net())),
        ("MCTS (temp=0.0)", MCTSAgent(num_simulations=5, temperature=0.0, model=small_net())),
    ]
    for name, agent in agents:
        move = agent.select_action(board)
        assert move in board.legal_moves, f"L'agent {name} a joué un coup illégal : {move}"


def test_mcts_policy_generation():
    agent = MCTSAgent(num_simulations=10, model=small_net())
    board = chess.Board()
    move, policy = agent.get_action_and_policy(board, temperature=1.0, add_noise=True)
    assert move in board.legal_moves
    assert policy.shape == (NUM_ACTIONS,)
    assert np.isclose(np.sum(policy), 1.0, atol=1e-5)


def start_compact():
    return encode_position(chess.Board())[1]


def test_replay_buffer_roundtrip():
    env = ChessEnvironment()
    buffer = ReplayBuffer(capacity=100)
    state = env.reset()
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy[[796, 1060]] = [0.25, 0.75]
    buffer.push(start_compact(), policy, 0.5)
    states, pis, zs = buffer.sample(1, "cpu")
    assert states.shape == (1, *state.shape)
    assert np.allclose(states[0].numpy(), state)
    assert np.allclose(pis[0].numpy(), policy)
    assert zs.shape == (1, 1) and float(zs[0, 0]) == 0.5


def test_trainer_step():
    env = ChessEnvironment()
    agent = MCTSAgent(num_simulations=5, model=small_net(), device="cpu")
    buffer = ReplayBuffer(capacity=100)
    trainer = Trainer(agent, lr=1e-3)

    env.reset()
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy[0] = 1.0
    buffer.push(start_compact(), policy, 1.0)
    buffer.push(start_compact(), policy, -1.0)

    p_loss, v_loss = trainer.train_step(buffer, batch_size=2)
    assert p_loss >= 0.0 and v_loss >= 0.0
    assert not agent.net.training  # remis en mode eval


def test_self_play_game_fills_buffer():
    random.seed(0)
    np.random.seed(0)
    env = ChessEnvironment(use_material_rewards=True)
    agent = MCTSAgent(num_simulations=4, model=small_net(), device="cpu")
    buffer = ReplayBuffer(capacity=100)
    steps, result, positions = Trainer(agent).play_self_game(env, buffer, max_steps=6)
    assert steps == positions == len(buffer) == 6
    assert result == "max_steps"
    _, _, zs = buffer.sample(6, "cpu")
    assert (zs.abs() <= 1.0).all()


def test_play_match_against_random():
    stats = play_match(RandomAgent(seed=1), RandomAgent(seed=2), num_games=2, max_plies=20)
    assert stats["wins"] + stats["draws"] + stats["losses"] == 2
    assert 0.0 <= stats["score"] <= 1.0


class ScriptedAgent:
    """Joue une liste de coups prédéfinie (pour contrôler l'issue d'une partie de self-play)."""
    def __init__(self, ucis):
        self.moves = [chess.Move.from_uci(u) for u in ucis]

    def get_action_and_policy(self, board, temperature=None, add_noise=False):
        move = self.moves.pop(0)
        policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
        policy[0] = 1.0
        return move, policy


def _queen_up_env():
    env = ChessEnvironment(use_material_rewards=True)

    def reset():
        env.board.set_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")   # Blancs : une dame d'avance
        return env.get_state()
    env.reset = reset
    return env


def test_material_target_not_given_to_real_draws():
    env = _queen_up_env()
    agent = ScriptedAgent(["e1f1", "e8f8", "f1e1", "f8e8"] * 2)
    buffer = ReplayBuffer(capacity=100)
    trainer = Trainer.__new__(Trainer)
    trainer.agent = agent
    steps, result, positions = trainer.play_self_game(env, buffer, max_steps=50, random_opening=(0, 0))
    assert result == "draw_repetition" and positions == 8
    assert all(z == 0.0 for z in buffer.zs[:len(buffer)])


def test_material_target_used_for_truncated_games():
    env = _queen_up_env()
    agent = ScriptedAgent(["e1f1", "e8f8"])
    buffer = ReplayBuffer(capacity=100)
    trainer = Trainer.__new__(Trainer)
    trainer.agent = agent
    _, result, _ = trainer.play_self_game(env, buffer, max_steps=2, random_opening=(0, 0))
    assert result == "max_steps"
    z_white, z_black = buffer.zs[:2]
    assert np.isclose(z_white, np.tanh(0.2 * 9)) and np.isclose(z_black, -np.tanh(0.2 * 9))


def test_make_opening_is_legal_and_not_terminal():
    from evaluate import make_opening
    from environment import get_outcome
    rng = random.Random(0)
    for _ in range(50):
        moves = make_opening(4, rng)
        board = chess.Board()
        for m in moves:
            assert m in board.legal_moves
            board.push(m)
        assert len(moves) == 4 and get_outcome(board) is None
    assert make_opening(0, rng) == []


def test_paired_openings_are_color_fair():
    # Un agent déterministe contre lui-même : chaque ouverture est jouée une fois avec chaque couleur,
    # donc les deux parties d'une paire sont identiques et le score vaut exactement 0.5.
    agent = GreedyAgent(model=small_net(), device="cpu")
    stats = play_match(agent, agent, num_games=6, max_plies=30, opening_plies=4, rng=random.Random(3))
    assert stats["score"] == 0.5
    assert stats["wins"] == stats["losses"]


def _filled_buffer(n=8):
    buffer = ReplayBuffer(capacity=100)
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy[796] = 1.0
    for i in range(n):
        buffer.push(start_compact(), policy, 1.0 if i % 2 else -1.0)
    return buffer


def test_value_only_step_leaves_policy_head_untouched():
    import torch
    agent = MCTSAgent(num_simulations=4, model=small_net(), device="cpu")
    trainer = Trainer(agent, lr=1e-2)
    policy_before = agent.net.policy_conv2.weight.detach().clone()
    value_before = agent.net.value_fc2.weight.detach().clone()
    trainer.train_step(_filled_buffer(), batch_size=8, policy_weight=0.0)
    # Seule la décroissance de poids d'AdamW (lr * 1e-4) touche la tête policy : négligeable
    assert torch.allclose(agent.net.policy_conv2.weight, policy_before, atol=1e-5)
    assert not torch.allclose(agent.net.value_fc2.weight, value_before)


def test_selfplay_agent_plays_the_games():
    random.seed(0)
    np.random.seed(0)
    candidate = MCTSAgent(num_simulations=2, model=small_net(), device="cpu")
    player = ScriptedAgent(["e2e4", "e7e5"])
    trainer = Trainer(candidate, selfplay_agent=player)
    env = ChessEnvironment()
    _, result, positions = trainer.play_self_game(env, ReplayBuffer(capacity=10), max_steps=2, random_opening=(0, 0))
    assert positions == 2 and [m.uci() for m in env.board.move_stack] == ["e2e4", "e7e5"]


def test_lr_rules():
    from train import lr_at, resolve_lr
    assert lr_at(1e-3, 0.0, True, 0.1) == 1e-3 and abs(lr_at(1e-3, 1.0, True, 0.1) - 1e-4) < 1e-12
    assert abs(lr_at(1e-3, 0.5, True, 0.1) - 5.5e-4) < 1e-12 and lr_at(1e-3, 0.7, False, 0.1) == 1e-3
    assert resolve_lr(None, "supervised.pt") == 1e-4
    assert resolve_lr(None, None) == 1e-3
    assert resolve_lr(3e-4, "supervised.pt") == 3e-4


def test_train_main_value_only_counting_and_best_file(tmp_path, monkeypatch):
    """
    Lancement réel de train.py (très petits paramètres) :
    - l'itération 1 n'entraîne pas (buffer < batch) et ne consomme donc pas la phase valeur seule ;
    - l'itération 2 est en valeur seule, la 3 entraîne aussi la policy ;
    - avec --gating, <save_path>_best.pt existe dès le départ, même sans promotion.
    """
    import csv
    import sys
    import train
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--num_games", "3", "--games_per_iteration", "1", "--max_steps", "4",
        "--batch_size", "8", "--num_simulations", "2", "--value_only_iterations", "1", "--full_search_fraction", "1",
        "--gating", "--gate_batch", "2", "--gate_max_games", "2", "--gate_every", "1", "--eval_every", "0",
        "--blocks", "1", "--channels", "16", "--workers", "2", "--parallel_games", "2", "--no-resign",
        "--save_path", str(tmp_path / "rl.pt"), "--seed", "0", "--no-strength_eval",
    ])
    train.main()
    assert (tmp_path / "rl_best.pt").exists()
    (log_path,) = (tmp_path / "logs").iterdir()
    rows = list(csv.DictReader(open(log_path)))
    assert [r["train_steps"] != "0" for r in rows] == [False, True, True]
    assert [r["value_only"] for r in rows] == ["", "1", "0"]
    assert [r["promoted"] for r in rows] == ["", "0", "0"]


def test_policy_head_optimizer_reset_after_value_only_phase():
    """
    Après une phase « valeur seule », la tête policy doit repartir avec un état AdamW neuf :
    son premier pas doit être identique à celui d'un optimiseur neuf (sinon la correction de biais,
    faussée par les pas à gradient nul, donne des pas trop grands).
    """
    import copy
    import torch
    buffer = ReplayBuffer(capacity=100)
    for i in range(16):  # pi variées pour que la tête policy ait un vrai gradient
        buffer.push_sparse(start_compact(), np.array([796 + i]), np.array([1.0]), 1.0 if i % 2 else -1.0)

    agent = MCTSAgent(num_simulations=2, model=small_net(), device="cpu")
    trainer = Trainer(agent, lr=1e-3)
    for _ in range(30):
        trainer.train_step(buffer, batch_size=8, policy_weight=0.0)
    assert trainer.reset_policy_head_optimizer_state() > 0
    assert all(p not in trainer.optimizer.state
               for n, p in agent.net.named_parameters() if n.startswith("policy_"))
    assert all(p in trainer.optimizer.state
               for n, p in agent.net.named_parameters() if n.startswith("value_"))

    fresh_agent = MCTSAgent(num_simulations=2, model=copy.deepcopy(agent.net), device="cpu")
    fresh = Trainer(fresh_agent, lr=1e-3)

    def policy_step(tr):
        before = tr.agent.net.policy_conv2.weight.detach().clone()
        random.seed(123)
        tr.train_step(buffer, batch_size=8, policy_weight=1.0)
        return tr.agent.net.policy_conv2.weight.detach() - before

    assert torch.allclose(policy_step(trainer), policy_step(fresh), atol=1e-7)
