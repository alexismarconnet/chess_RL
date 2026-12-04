import random
import numpy as np
import torch
import torch.optim as optim
from environment import ChessEnvironment
from agent.mcts_agent import MCTSAgent
from engine.mcts import SearchResult, run_sync
from engine.games import selfplay_game, scripted_player
from training.replay_buffer import ReplayBuffer
from training.losses import compute_losses
from models import param_groups


def sync_player(agent):
    """Joueur séquentiel (engine.games) à partir d'un agent : recherche MCTS de l'agent, sinon son API."""
    if isinstance(agent, MCTSAgent):
        def player(board, temperature, add_noise, root, sims=None, prune=False):
            return agent.search(board, temperature=temperature, add_noise=add_noise, rng=np.random, root=root,
                                num_simulations=sims, prune=prune)
        return player
    if hasattr(agent, "get_action_and_policy"):
        return scripted_player(agent)

    def player(board, temperature, add_noise, root, **_):
        return SearchResult(agent.select_action(board), None, None, 0.0)
        yield  # noqa
    return player


def sync_evaluator(net, items):
    """En séquentiel, l'identifiant de réseau d'une demande est l'agent MCTS lui-même."""
    return net.evaluate(net, items)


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
        self.optimizer = optim.AdamW(param_groups(self.agent.net, weight_decay), lr=lr)

    def train_step(self, buffer: ReplayBuffer, batch_size: int = 256, policy_weight: float = 1.0,
                   recorder=None, sample_update: bool = False):
        """
        Une mise à jour des poids : policy_weight * perte Policy (cross-entropy vs pi MCTS)
        + perte Value (MSE vs z). policy_weight=0 n'entraîne que la valeur.
        Renvoie (policy_loss, value_loss), ou (0.0, 0.0) si le buffer est trop petit.
        `recorder` (training.run_metrics.RunRecorder) : reçoit les pertes et la norme du gradient (avant clipping) ;
        avec `sample_update`, il mesure aussi la taille relative de cette mise à jour des poids.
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
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        if recorder is not None and sample_update:
            recorder.before_update()
        self.optimizer.step()
        if recorder is not None:
            if sample_update:
                recorder.after_update()
            recorder.step(policy_loss, value_loss, grad_norm)

        net.eval()
        return policy_loss.item(), value_loss.item()

    def play_self_game(self, env: ChessEnvironment, buffer: ReplayBuffer, max_steps: int = 400,
                       temperature_moves: int = 30, random_opening=(2, 4), reuse_tree: bool = False,
                       resign=None, full_fraction: float = 1.0, fast_simulations: int = None, prune: bool = False):
        """
        Joue une partie de self-play (en séquentiel) et ajoute ses positions au buffer.
        La logique de la partie est dans engine.games.selfplay_game (partagée avec le moteur parallèle) :
        ouverture aléatoire de longueur paire, MCTS avec bruit de Dirichlet, température 1.0 pendant
        `temperature_moves` coups puis 0, recherches complètes / rapides (`full_fraction`), cibles z
        (±1 victoire, 0 nulle, matériel pour les parties coupées si activé).
        Renvoie (nombre de coups joués, résultat, nombre de positions ajoutées).
        """
        record = run_sync(selfplay_game(env, sync_player(getattr(self, "selfplay_agent", None) or self.agent),
                                        random, max_steps=max_steps, temperature_moves=temperature_moves,
                                        random_opening=random_opening, reuse_tree=reuse_tree, resign=resign,
                                        full_fraction=full_fraction, fast_simulations=fast_simulations,
                                        prune=prune),
                          sync_evaluator)
        for st, pol, z in zip(record["states"], record["policies"], record["zs"]):
            buffer.push(st, pol, z)
        return record["steps"], record["result"], len(record["states"])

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
