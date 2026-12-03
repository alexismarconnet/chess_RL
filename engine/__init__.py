"""
Moteur de recherche et de parties, SANS dépendance à torch (utilisable dans des processus workers).

- mcts.py   : recherche MCTS « reprenable » (générateur) : elle cède les positions à évaluer
              au lieu d'appeler le réseau, puis reprend avec les résultats.
- games.py  : parties de self-play et de match, écrites une seule fois sous forme de générateurs.
- resign.py : calibration du seuil d'abandon.
- worker.py : processus worker (fait avancer plusieurs parties à la fois).
Les parties qui utilisent torch sont dans engine/gpu.py (évaluation) et engine/parallel.py (serveur).
"""
from .mcts import MCTSNode, SearchConfig, SearchResult, search, run_sync

__all__ = ["MCTSNode", "SearchConfig", "SearchResult", "search", "run_sync"]
