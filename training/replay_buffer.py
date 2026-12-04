import random
import numpy as np
import torch
from environment.board_encoder import COMPACT_SIZE, NUM_ACTIONS


class ReplayBuffer:
    """
    Mémoire tampon circulaire des positions de self-play (état, politique MCTS pi, valeur z).

    Stockage compact en tableaux numpy (environ 0,5 Ko par position) :
    - état : encodage compact (17 int64, environment/board_encoder.encode_position), décodé au tirage sur le device ;
    - pi : creuse, au plus `max_moves` coups (indices int16, -1 = vide ; probabilités float16). Au-delà, seuls les
      `max_moves` coups les plus visités sont gardés et renormalisés (compteur `truncated`) ;
    - z : float32.
    Le tirage se fait par indices aléatoires (module `random`) en O(lot), et le contenu peut être sauvegardé
    dans le checkpoint (state_dict / load_state_dict).
    """
    def __init__(self, capacity: int = 100_000, max_moves: int = 96):
        self.capacity = capacity
        self.max_moves = max_moves
        self.compacts = np.zeros((capacity, COMPACT_SIZE), dtype=np.int64)
        self.pi_idx = np.full((capacity, max_moves), -1, dtype=np.int16)
        self.pi_prob = np.zeros((capacity, max_moves), dtype=np.float16)
        self.zs = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.next = 0          # prochaine case écrite (la plus ancienne une fois plein)
        self.truncated = 0

    def push(self, compact: np.ndarray, policy: np.ndarray, value: float):
        """Ajoute une position ; `policy` est dense (taille NUM_ACTIONS)."""
        idx = np.flatnonzero(policy)
        self.push_sparse(compact, idx, policy[idx], value)

    def push_sparse(self, compact: np.ndarray, idx: np.ndarray, probs: np.ndarray, value: float):
        """Ajoute une position dont pi est creuse (indices des coups, probabilités)."""
        idx = np.asarray(idx, dtype=np.int64)
        probs = np.asarray(probs, dtype=np.float32)
        if len(idx) > self.max_moves:
            keep = np.argsort(-probs, kind="stable")[:self.max_moves]
            idx, probs = idx[keep], probs[keep] / probs[keep].sum()
            self.truncated += 1
        i = self.next
        self.compacts[i] = compact
        self.pi_idx[i] = -1
        self.pi_idx[i, :len(idx)] = idx
        self.pi_prob[i] = 0
        self.pi_prob[i, :len(idx)] = probs
        self.zs[i] = value
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device):
        """Mini-lot aléatoire (sans remise) : (états (B, NUM_PLANES, 8, 8), pi dense (B, NUM_ACTIONS), z (B, 1))."""
        from engine.gpu import decode_compact_torch
        device = torch.device(device)
        rows = np.array(random.sample(range(self.size), batch_size), dtype=np.int64)
        states = decode_compact_torch(self.compacts[rows], device)
        idx = torch.from_numpy(self.pi_idx[rows].astype(np.int64))
        probs = torch.from_numpy(self.pi_prob[rows].astype(np.float32))
        valid = idx >= 0
        policies = torch.zeros(batch_size, NUM_ACTIONS)
        policies[torch.nonzero(valid, as_tuple=True)[0], idx[valid]] = probs[valid]
        values = torch.from_numpy(self.zs[rows]).unsqueeze(1)
        return states, policies.to(device), values.to(device)

    def __len__(self):
        return self.size

    def _ordered(self):
        """Indices des positions stockées, de la plus ancienne à la plus récente."""
        start = self.next if self.size == self.capacity else 0
        return (start + np.arange(self.size)) % self.capacity

    def state_dict(self) -> dict:
        """Contenu du buffer (positions dans l'ordre d'arrivée), en tenseurs pour torch.save(weights_only=True)."""
        order = self._ordered()
        return {"compacts": torch.from_numpy(self.compacts[order]), "pi_idx": torch.from_numpy(self.pi_idx[order]),
                "pi_prob": torch.from_numpy(self.pi_prob[order]), "zs": torch.from_numpy(self.zs[order])}

    def load_state_dict(self, state: dict):
        """Recharge un contenu sauvegardé (les plus récentes positions si la capacité a diminué)."""
        n = min(len(state["zs"]), self.capacity)
        k = min(state["pi_idx"].shape[1], self.max_moves)
        self.compacts[:n] = state["compacts"][-n:].cpu().numpy()
        self.pi_idx[:n] = -1
        self.pi_idx[:n, :k] = state["pi_idx"][-n:, :k].cpu().numpy()
        self.pi_prob[:n] = 0
        self.pi_prob[:n, :k] = state["pi_prob"][-n:, :k].cpu().numpy()
        self.zs[:n] = state["zs"][-n:].cpu().numpy()
        self.size = n
        self.next = n % self.capacity
