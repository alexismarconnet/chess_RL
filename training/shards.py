"""
Shards de positions pour le supervisé à grande échelle (écrits par tools/prepare_supervised.py,
lus par train_supervised.py --data_dir).

Un shard NOM est fait de trois fichiers .npy non compressés (lisibles en mmap, sans tout charger en RAM) :
  NOM.compact.npy  (N, 17) int64  encodage compact de la position (environment/board_encoder.encode_position)
  NOM.action.npy   (N,)    int16  coup joué (move_to_action)
  NOM.z.npy        (N,)    int8   résultat de la partie vu du joueur au trait (+1, 0, -1)
Le dossier contient aussi meta.json, écrit en dernier : sa présence signale une préparation complète.
"""
import json
import os
import numpy as np

FIELDS = ("compact", "action", "z")
META_FILE = "meta.json"

# Parties exclues du supervisé : leur résultat ne reflète pas la position (perte au temps, partie abandonnée
# sans jouer, infraction). « Normal », « Insufficient material » ou en-tête absent : partie gardée.
EXCLUDED_TERMINATIONS = {"Time forfeit", "Abandoned", "Rules infraction"}


def excluded_termination(headers) -> bool:
    """La partie (en-têtes PGN) doit-elle être exclue à cause de sa terminaison ?"""
    return headers.get("Termination", "Normal") in EXCLUDED_TERMINATIONS


def shard_paths(directory: str, name: str) -> dict:
    return {field: os.path.join(directory, f"{name}.{field}.npy") for field in FIELDS}


def write_shard(directory: str, name: str, compact: np.ndarray, action: np.ndarray, z: np.ndarray):
    assert len(compact) == len(action) == len(z)
    paths = shard_paths(directory, name)
    np.save(paths["compact"], np.ascontiguousarray(compact, dtype=np.int64))
    np.save(paths["action"], np.ascontiguousarray(action, dtype=np.int16))
    np.save(paths["z"], np.ascontiguousarray(z, dtype=np.int8))


def load_shard(directory: str, name: str, mmap: bool = True):
    """(compact, action, z) d'un shard, en mmap par défaut."""
    paths = shard_paths(directory, name)
    mode = "r" if mmap else None
    return tuple(np.load(paths[field], mmap_mode=mode) for field in FIELDS)


def read_meta(directory: str) -> dict:
    path = os.path.join(directory, META_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' introuvable : préparez d'abord les données avec tools/prepare_supervised.py.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_meta(directory: str, meta: dict):
    with open(os.path.join(directory, META_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
