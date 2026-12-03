import random
from collections import deque
import numpy as np
import torch
from environment.board_encoder import NUM_ACTIONS


class ReplayBuffer:
    """
    Mémoire tampon (Experience Replay) de transitions AlphaZero (état, politique MCTS pi, valeur z).

    Stockage compact : état en float16, pi en format creux (indices int16 + probabilités float16).
    Les vecteurs denses ne sont reconstruits qu'au moment de `sample`.
    """
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, policy: np.ndarray, value: float):
        """Ajoute une transition (pi est fourni sous forme dense de taille NUM_ACTIONS)."""
        idx = np.flatnonzero(policy).astype(np.int16)
        probs = policy[idx].astype(np.float16)
        self.buffer.append((state.astype(np.float16), idx, probs, float(value)))

    def push_sparse(self, state: np.ndarray, idx: np.ndarray, probs: np.ndarray, value: float):
        """Ajoute une transition dont pi est déjà creuse (idx int16, probs float16), comme push() la stocke."""
        self.buffer.append((state.astype(np.float16), idx, probs, float(value)))

    def sample(self, batch_size: int, device: torch.device):
        """Tire un mini-lot aléatoire et le convertit en tenseurs PyTorch (états, pi dense, z)."""
        batch = random.sample(self.buffer, batch_size)

        states = np.stack([b[0] for b in batch]).astype(np.float32)
        policies = np.zeros((batch_size, NUM_ACTIONS), dtype=np.float32)
        for row, (_, idx, probs, _) in enumerate(batch):
            policies[row, idx] = probs
        values = np.array([b[3] for b in batch], dtype=np.float32)

        return (
            torch.from_numpy(states).to(device),
            torch.from_numpy(policies).to(device),
            torch.from_numpy(values).unsqueeze(1).to(device),
        )

    def __len__(self):
        return len(self.buffer)
