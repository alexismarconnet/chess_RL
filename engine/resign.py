"""
Calibration du seuil d'abandon (comme AlphaZero) : on choisit le seuil le plus agressif tel que,
sur les parties jouées SANS abandon (parties de contrôle, ou abandon encore désactivé), moins de
`target_fp` des camps qui auraient abandonné n'ont en réalité pas perdu (faux abandons).

Chaque partie fournit, pour chaque camp, w = le plus petit « max des k dernières valeurs de la racine » :
le camp aurait abandonné avec le seuil t si et seulement si w < t.
"""
from collections import deque
import numpy as np
import chess


class ResignCalibrator:
    def __init__(self, max_threshold: float = -0.8, target_fp: float = 0.05, min_games: int = 50,
                 min_resigners: int = 20, history: int = 3000):
        self.max_threshold = max_threshold
        self.target_fp = target_fp
        self.min_games = min_games
        self.min_resigners = min_resigners
        self.records = deque(maxlen=history)   # (w_blancs, w_noirs, gagnant : 1 Blancs, 0 Noirs, -1 nulle)

    def add(self, resign_w, winner):
        """À appeler uniquement pour une partie où aucun abandon n'a été exécuté."""
        w_white, w_black = resign_w
        self.records.append((w_white, w_black, -1 if winner is None else int(winner == chess.WHITE)))

    def false_positive_rate(self, t: float):
        """(taux de faux abandons, nombre de camps qui auraient abandonné) pour le seuil t."""
        if not self.records:
            return 0.0, 0
        r = np.array(self.records, dtype=np.float64)
        would_white = r[:, 0] < t
        would_black = r[:, 1] < t
        fp = np.sum(would_white & (r[:, 2] != 0)) + np.sum(would_black & (r[:, 2] != 1))
        n = int(would_white.sum() + would_black.sum())
        return (fp / n if n else 0.0), n

    def threshold(self):
        """Seuil actuel, ou None (abandon désactivé) tant que la calibration n'est pas fiable."""
        if len(self.records) < self.min_games:
            return None
        for t in np.arange(self.max_threshold, -1.0, -0.01):   # du plus agressif au plus prudent
            rate, n = self.false_positive_rate(t)
            if n < self.min_resigners:
                return None
            if rate <= self.target_fp:
                return float(round(t, 2))
        return None

    def state_dict(self) -> dict:
        return {"records": list(self.records)}

    def load_state_dict(self, state: dict):
        self.records.extend(tuple(x) for x in state.get("records", []))
