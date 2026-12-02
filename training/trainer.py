import math
import random
import torch
import torch.optim as optim
import chess
from environment import ChessEnvironment, material_diff_pawns
from agent.mcts_agent import MCTSAgent
from training.replay_buffer import ReplayBuffer
from training.losses import compute_losses


class Trainer:
    """
    Gestionnaire d'entraînement AlphaZero : génération de parties (self-play MCTS)
    et descente de gradient sur les cibles (pi, z).
    """
    def __init__(self, agent: MCTSAgent, lr: float = 1e-3, weight_decay: float = 1e-4,
                 selfplay_agent: MCTSAgent = None):
        """
        - `agent` : le modèle entraîné (candidat).
        - `selfplay_agent` : l'agent qui JOUE les parties de self-play (défaut : `agent`).
          Avec le gating, c'est le meilleur modèle validé, pour qu'un candidat dégradé
          ne produise pas lui-même ses données d'entraînement.
        """
        self.agent = agent
        self.selfplay_agent = selfplay_agent
        self.optimizer = optim.AdamW(self.agent.net.parameters(), lr=lr, weight_decay=weight_decay)

    def train_step(self, buffer: ReplayBuffer, batch_size: int = 256, policy_weight: float = 1.0):
        """
        Une mise à jour des poids : policy_weight * perte Policy (cross-entropy vs pi MCTS)
        + perte Value (MSE vs z). policy_weight=0 n'entraîne que la valeur.
        Renvoie (policy_loss, value_loss), ou (0.0, 0.0) si le buffer est trop petit.
        """
        if len(buffer) < batch_size:
            return 0.0, 0.0

        net = self.agent.net
        net.train()
        states, target_policies, target_values = buffer.sample(batch_size, self.agent.device)

        policy_loss, value_loss, _ = compute_losses(self.agent.model, states, target_policies, target_values)
        total_loss = policy_weight * policy_loss + value_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        self.optimizer.step()

        net.eval()
        return policy_loss.item(), value_loss.item()

    def play_self_game(self, env: ChessEnvironment, buffer: ReplayBuffer, max_steps: int = 250,
                       temperature_moves: int = 30, random_opening=(2, 4)):
        """
        Joue une partie de self-play et ajoute ses positions au buffer.
        - Ouverture : entre random_opening[0] et random_opening[1] coups légaux aléatoires (non stockés).
        - Puis MCTS avec bruit de Dirichlet ; température 1.0 pendant `temperature_moves` coups, puis 0.
        - Cible z du point de vue du joueur au trait : ±1 en cas de mat, 0.0 pour une nulle.
          Pour une partie tronquée (max_steps) : 0.0, ou tanh(0.2 * différence de matériel en pions)
          si `env.use_material_rewards` est activé (seule forme de reward shaping utilisée).
        Renvoie (nombre de coups MCTS joués, résultat, nombre de positions ajoutées).
        """
        state = env.reset()
        done = False
        info = {}

        for _ in range(random.randint(*random_opening)):
            legal_moves = env.get_legal_moves()
            if not legal_moves:
                break
            state, _, done, info = env.step(random.choice(legal_moves))
            if done:
                break

        steps = 0
        game_history = []
        player = getattr(self, "selfplay_agent", None) or self.agent

        while not done and steps < max_steps:
            temperature = 1.0 if steps < temperature_moves else 0.0
            move, policy = player.get_action_and_policy(env.board, temperature=temperature, add_noise=True)
            if move is None:
                break

            game_history.append((state, policy, env.board.turn))
            state, _, done, info = env.step(move)
            steps += 1

        result = info.get("result", "draw") if done else "max_steps"
        winner = None
        if result == "white_win":
            winner = chess.WHITE
        elif result == "black_win":
            winner = chess.BLACK

        final_board = env.board
        for st, pol, turn in game_history:
            if winner is not None:
                z = 1.0 if winner == turn else -1.0
            elif result == "max_steps" and env.use_material_rewards:
                # Partie coupée : issue inconnue -> estimation par le matériel.
                # Une nulle réellement survenue reste à 0 (sinon répéter avec du matériel
                # d'avance serait récompensé, ce qui encourage les répétitions).
                z = math.tanh(0.2 * material_diff_pawns(final_board, turn))
            else:
                z = 0.0
            buffer.push(st, pol, z)

        return steps, result, len(game_history)

    def reset_policy_head_optimizer_state(self) -> int:
        """
        Efface l'état AdamW (moments et compteur de pas) des paramètres de la tête policy.
        À appeler quand la policy recommence à apprendre après une phase « valeur seule » :
        pendant cette phase, ses gradients sont nuls mais AdamW avance quand même son compteur,
        ce qui fausse la correction de biais et donne ensuite des pas jusqu'à ~2x trop grands.
        Avec un état neuf, les premiers pas de la policy ont la taille prévue (lr).
        Renvoie le nombre de paramètres réinitialisés.
        """
        count = 0
        for name, param in self.agent.net.named_parameters():
            if name.startswith("policy_") and self.optimizer.state.pop(param, None) is not None:
                count += 1
        return count

    # Sauvegarde / reprise de l'état de l'optimiseur
    def state_dict(self) -> dict:
        return self.optimizer.state_dict()

    def load_state_dict(self, state: dict):
        self.optimizer.load_state_dict(state)
