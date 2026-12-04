"""
Convertit des parties PGN (fichiers .pgn, ou archives .zip de PGN lues sans décompression sur le disque)
en shards binaires pour `train_supervised.py --data_dir` (format : training/shards.py).

    python -m tools.prepare_supervised data/lichess_elite_*.zip --out data/shards/elite

- Les parties terminées (1-0, 0-1, 1/2-1/2) sont gardées, sans filtre de niveau ni de cadence, sauf celles
  dont la terminaison fausse le résultat (perte au temps, abandon, infraction : training/shards.py).
  Une partie dont un coup est illégal ou illisible est coupée juste avant ce coup.
- Chaque position donne : encodage compact (17 int64), coup joué (int16), résultat vu du joueur au trait (int8).
- Une partie sur `--val_every` (choisie selon le hash de son texte, donc stable) va dans le shard « val ».
- Les parties sont analysées en parallèle (`--workers` processus) ; l'ordre de sortie est déterministe.
"""
import argparse
import io
import re
import logging
import os
import sys
import time
import zipfile
import zlib
from collections import Counter, deque
from multiprocessing import Pool
import numpy as np
import chess
import chess.pgn
from environment.board_encoder import COMPACT_SIZE, ENCODING_VERSION, encode_position, move_to_action
from engine.progress import Progress, format_duration
from training.shards import FIELDS, META_FILE, excluded_termination, write_meta, write_shard

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
CHUNK_GAMES = 256


# ----------------------------------------------------------------------
# Lecture : textes bruts des parties (octets), avec le nombre d'octets lus
# ----------------------------------------------------------------------
def open_sources(paths):
    """Liste de (nom, taille décompressée, ouvreur binaire) pour chaque PGN, y compris dans les .zip."""
    sources = []
    for path in paths:
        if path.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as zf:
                members = [m for m in zf.infolist() if m.filename.lower().endswith(".pgn")]
            if not members:
                raise ValueError(f"Aucun fichier .pgn dans '{path}'.")
            for m in members:
                sources.append((f"{path}:{m.filename}", m.file_size,
                                lambda p=path, name=m.filename: _open_member(p, name)))
        elif path.lower().endswith(".pgn"):
            sources.append((path, os.path.getsize(path), lambda p=path: open(p, "rb")))
        else:
            raise ValueError(f"Fichier non pris en charge (attendu .pgn ou .zip) : '{path}'.")
    return sources


def _open_member(zip_path, name):
    zf = zipfile.ZipFile(zip_path)
    f = zf.open(name)
    f.close_zip = zf.close
    return f


def iter_game_texts(sources, counter):
    """Textes bruts (bytes) des parties, dans l'ordre ; `counter["bytes"]` suit les octets lus."""
    for _, _, opener in sources:
        f = opener()
        try:
            lines = []
            for line in f:
                counter["bytes"] += len(line)
                if line.startswith(b"[Event ") and lines:
                    yield b"".join(lines)
                    lines = []
                lines.append(line)
            if lines:
                yield b"".join(lines)
        finally:
            f.close()
            getattr(f, "close_zip", lambda: None)()


# ----------------------------------------------------------------------
# Analyse (dans les processus du pool)
# ----------------------------------------------------------------------
def _init_worker():
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)   # erreurs comptées, pas affichées


TERMINATION_PREFIX = "termination:"


def termination_of(text: bytes) -> str:
    """Valeur de l'en-tête Termination d'une partie PGN (texte brut), "?" si absente."""
    match = re.search(rb'\[Termination "([^"]*)"\]', text)
    return match.group(1).decode("utf-8", errors="replace") if match else "?"


def game_samples(text: bytes):
    """
    (liste de (compact, action, z), statut) ;
    statut : "ok", "truncated", "no_result", "termination", "unreadable", "empty".
    """
    try:
        game = chess.pgn.read_game(io.StringIO(text.decode("utf-8", errors="ignore")))
    except Exception:
        return [], "unreadable"
    if game is None:
        return [], "unreadable"
    result = RESULTS.get(game.headers.get("Result", "*"))
    if result is None:
        return [], "no_result"
    if excluded_termination(game.headers):
        return [], "termination"
    status = "truncated" if game.errors else "ok"
    samples = []
    try:
        board = game.board()
        for move in game.mainline_moves():
            if move not in board.legal_moves:
                status = "truncated"
                break
            z = result if board.turn == chess.WHITE else -result
            samples.append((encode_position(board)[1], move_to_action(move, board.turn), z))
            board.push(move)
    except Exception:
        status = "truncated"
    if not samples:
        return [], "empty"
    return samples, status


def _pack(samples):
    if not samples:
        return (np.empty((0, COMPACT_SIZE), np.int64), np.empty(0, np.int16), np.empty(0, np.int8))
    return (np.stack([s[0] for s in samples]), np.array([s[1] for s in samples], np.int16),
            np.array([s[2] for s in samples], np.int8))


def process_chunk(args):
    texts, val_every = args
    train, val = [], []
    stats = Counter()
    for text in texts:
        samples, status = game_samples(text)
        stats[status] += 1
        if status == "termination":
            stats[TERMINATION_PREFIX + termination_of(text)] += 1
        if samples:
            is_val = val_every > 0 and zlib.crc32(text) % val_every == 0
            (val if is_val else train).extend(samples)
            stats["val_games" if is_val else "train_games"] += 1
    return _pack(train), _pack(val), stats


# ----------------------------------------------------------------------
# Écriture des shards
# ----------------------------------------------------------------------
class ShardWriter:
    def __init__(self, out_dir: str, shard_size: int):
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.pending = []      # morceaux (compact, action, z) pas encore écrits
        self.n_pending = 0
        self.names = []
        self.sizes = []

    def add(self, arrays):
        if len(arrays[0]):
            self.pending.append(arrays)
            self.n_pending += len(arrays[0])
        while self.n_pending >= self.shard_size:
            self._flush(self.shard_size)

    def _flush(self, size):
        merged = [np.concatenate([p[i] for p in self.pending]) for i in range(len(FIELDS))]
        name = f"train_{len(self.names):04d}"
        write_shard(self.out_dir, name, *(m[:size] for m in merged))
        self.names.append(name)
        self.sizes.append(size)
        rest = [m[size:] for m in merged]
        self.pending = [rest] if len(rest[0]) else []
        self.n_pending = len(rest[0])

    def close(self):
        if self.n_pending:
            self._flush(self.n_pending)


def prepare(paths, out_dir: str, workers: int = None, shard_size: int = 1_000_000, val_every: int = 50,
            max_games: int = None, overwrite: bool = False, quiet: bool = False) -> dict:
    sources = open_sources(paths)
    if os.path.isdir(out_dir) and any(n.endswith(".npy") or n == META_FILE for n in os.listdir(out_dir)):
        if not overwrite:
            raise FileExistsError(f"'{out_dir}' contient déjà des shards : choisissez un autre --out "
                                  f"ou ajoutez --overwrite.")
        for n in os.listdir(out_dir):
            if n.endswith(".npy") or n == META_FILE:
                os.remove(os.path.join(out_dir, n))
    os.makedirs(out_dir, exist_ok=True)

    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    total_mb = max(1, round(sum(s[1] for s in sources) / 1e6))
    counter = {"bytes": 0}
    stats = Counter()
    writer = ShardWriter(out_dir, shard_size)
    val_parts = []
    t0 = time.monotonic()

    def chunks():
        texts, n = [], 0
        for text in iter_game_texts(sources, counter):
            if max_games is not None and n >= max_games:
                break
            texts.append(text)
            n += 1
            if len(texts) == CHUNK_GAMES:
                yield texts
                texts = []
        if texts:
            yield texts

    def status(_):
        return f"{stats['train_games'] + stats['val_games']:,} parties gardées".replace(",", " ")

    stream = None if not quiet else open(os.devnull, "w")
    with Pool(workers, initializer=_init_worker) as pool, \
            Progress("Préparation", total_mb, extra=status, unit="Mo", stream=stream) as bar:
        inflight = deque()   # résultats dans l'ordre d'envoi, au plus 4 lots par worker en attente

        def collect():
            train, val, st = inflight.popleft().get()
            writer.add(train)
            if len(val[0]):
                val_parts.append(val)
            stats.update(st)
            bar(min(total_mb, round(counter["bytes"] / 1e6)))

        for texts in chunks():
            inflight.append(pool.apply_async(process_chunk, ((texts, val_every),)))
            while len(inflight) >= 4 * workers:
                collect()
        while inflight:
            collect()
        if max_games is None:
            bar(total_mb)
    if stream is not None:
        stream.close()
    writer.close()

    val = [np.concatenate([p[i] for p in val_parts]) if val_parts else _pack([])[i] for i in range(len(FIELDS))]
    write_shard(out_dir, "val", *val)
    meta = {
        "sources": [s[0] for s in sources],
        "games": stats["train_games"] + stats["val_games"],
        "train_games": stats["train_games"], "val_games": stats["val_games"],
        "train_positions": int(sum(writer.sizes)), "val_positions": int(len(val[0])),
        "train_shards": writer.names, "shard_sizes": writer.sizes,
        "encoding_version": ENCODING_VERSION,
        "rejected": {k: stats[k] for k in ("no_result", "termination", "unreadable", "empty")},
        "rejected_terminations": {k[len(TERMINATION_PREFIX):]: v for k, v in sorted(stats.items())
                                  if k.startswith(TERMINATION_PREFIX)},
        "truncated_games": stats["truncated"],
        "val_every": val_every, "max_games": max_games,
        "seconds": round(time.monotonic() - t0, 1),
    }
    write_meta(out_dir, meta)   # en dernier : signale une préparation complète
    return meta


def main():
    parser = argparse.ArgumentParser(description="PGN / zip de PGN -> shards binaires pour train_supervised.py --data_dir.")
    parser.add_argument("inputs", nargs="+", help="Fichiers .pgn ou .zip (ex : data/lichess_elite_*.zip).")
    parser.add_argument("--out", required=True, help="Dossier de sortie (ex : data/shards/elite).")
    parser.add_argument("--workers", type=int, default=None, help="Processus d'analyse (défaut : nb de cœurs - 2).")
    parser.add_argument("--shard_size", type=int, default=1_000_000, help="Positions par shard.")
    parser.add_argument("--val_every", type=int, default=50, help="Une partie sur N va en validation (0 : aucune).")
    parser.add_argument("--max_games", type=int, default=None, help="Nombre max de parties lues (essais).")
    parser.add_argument("--overwrite", action="store_true", help="Remplacer les shards existants de --out.")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    try:
        meta = prepare(args.inputs, args.out, args.workers, args.shard_size, args.val_every, args.max_games,
                       args.overwrite)
    except (FileExistsError, ValueError, FileNotFoundError) as e:
        print(f"Erreur : {e}")
        sys.exit(1)
    print(f"Parties gardées : {meta['games']:,} (train {meta['train_games']:,}, val {meta['val_games']:,})".replace(",", " "))
    print(f"Positions : train {meta['train_positions']:,} en {len(meta['train_shards'])} shards, "
          f"val {meta['val_positions']:,}".replace(",", " "))
    print(f"Rejetées : {meta['rejected']} | coupées (coup illisible) : {meta['truncated_games']}")
    if meta["rejected_terminations"]:
        print(f"Terminations exclues : {meta['rejected_terminations']}")
    print(f"Durée : {format_duration(meta['seconds'])} -> {args.out}")


if __name__ == "__main__":
    main()
