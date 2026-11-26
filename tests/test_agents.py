import random
import chess
import numpy as np
from agent import RandomAgent, GreedyAgent, EpsilonGreedyAgent, UCBAgent, MCTSAgent
from models import ChessNet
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


def test_replay_buffer_roundtrip():
    env = ChessEnvironment()
    buffer = ReplayBuffer(capacity=100)
    state = env.reset()
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy[[796, 1060]] = [0.25, 0.75]
    buffer.push(state, policy, 0.5)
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

    state = env.reset()
    policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
    policy[0] = 1.0
    buffer.push(state, policy, 1.0)
    buffer.push(state, policy, -1.0)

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
    assert all(entry[3] == 0.0 for entry in buffer.buffer)


def test_material_target_used_for_truncated_games():
    env = _queen_up_env()
    agent = ScriptedAgent(["e1f1", "e8f8"])
    buffer = ReplayBuffer(capacity=100)
    trainer = Trainer.__new__(Trainer)
    trainer.agent = agent
    _, result, _ = trainer.play_self_game(env, buffer, max_steps=2, random_opening=(0, 0))
    assert result == "max_steps"
    z_white, z_black = (entry[3] for entry in buffer.buffer)
    assert np.isclose(z_white, np.tanh(0.2 * 9)) and np.isclose(z_black, -np.tanh(0.2 * 9))
