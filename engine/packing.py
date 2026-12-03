"""Empaquetage des demandes d'évaluation (sans torch : utilisé par les workers et par le serveur)."""
import numpy as np


def pack_items(items):
    """[(clé, compact, actions)] -> (compacts (M, 17), actions concaténées int16, longueurs int32)."""
    compacts = np.stack([it[1] for it in items])
    lengths = np.array([len(it[2]) for it in items], dtype=np.int32)
    actions = np.concatenate([it[2] for it in items]).astype(np.int16) if items else np.zeros(0, np.int16)
    return compacts, actions, lengths


def unpack_results(legal: np.ndarray, values: np.ndarray, lengths: np.ndarray):
    """Inverse de l'empaquetage : [(logits légaux, valeur float)] par position."""
    out, start = [], 0
    for length, value in zip(lengths.tolist(), values.tolist()):
        out.append((legal[start:start + length], value))
        start += length
    return out
