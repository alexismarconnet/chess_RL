"""
Processus worker (lancé par engine/parallel.py avec `python -m engine.worker ADRESSE_SOCKET_UNIX`).
N'importe pas torch : il fait avancer plusieurs parties (générateurs de engine/games.py) et
transmet leurs demandes d'évaluation au serveur GPU (processus principal).

Protocole (une réponse du worker pour chaque message du serveur) :
  serveur -> worker : {"results": {net: (logits légaux concaténés, valeurs)}, "new": [(gid, spec), ...]}
                      ou "stop"
  worker -> serveur : {"batches": {net: (gids, nb par partie, compacts, actions, longueurs)},
                       "finished": [(gid, record)]}   ou {"error": texte}
"""
import os
import random
import sys
import traceback
from multiprocessing.connection import Client
import numpy as np
from environment.chess_env import ChessEnvironment
from engine.mcts import search
from engine.games import selfplay_game, match_game, random_player
from engine.uci import uci_player, close_engines
from engine.packing import pack_items, unpack_results


def mcts_player(net, cfg, rng_np, reuse_tree: bool = True):
    def player(board, temperature, add_noise, root, sims=None, prune=False):
        return search(board, cfg, net, add_noise=add_noise, temperature=temperature, rng=rng_np,
                      root=root if reuse_tree else None, num_simulations=sims, prune=prune)
    return player


def make_player(pspec, rng_py, rng_np):
    if pspec["kind"] == "random":
        return random_player(rng_py)
    if pspec["kind"] == "uci":
        return uci_player(pspec["cmd"], pspec["elo"], pspec["movetime"])
    return mcts_player(pspec["net"], pspec["cfg"], rng_np, pspec.get("reuse_tree", True))


def compact_record(record):
    """Positions de self-play allégées : état compact + pi creuse (float16, comme dans push())."""
    states = record.pop("states")   # encodages compacts (décodés par le processus principal)
    sparse = []
    for pol in record.pop("policies"):
        idx = np.flatnonzero(pol).astype(np.int16)
        sparse.append((idx, pol[idx].astype(np.float16)))
    record["positions"] = list(zip(states, sparse, record["zs"]))
    del record["zs"]
    return record


def make_game(spec, rng_py, rng_np):
    if spec["type"] == "selfplay":
        env = ChessEnvironment(use_material_rewards=spec["use_material"])
        player = mcts_player(spec["net"], spec["cfg"], rng_np)
        gen = selfplay_game(env, player, rng_py, max_steps=spec["max_steps"],
                            temperature_moves=spec["temperature_moves"], random_opening=spec["random_opening"],
                            reuse_tree=spec["reuse_tree"], resign=spec["resign"],
                            full_fraction=spec["full_fraction"], fast_simulations=spec["fast_simulations"],
                            prune=spec["prune"])
        return gen, compact_record
    if spec["type"] == "match":
        white = make_player(spec["white"], rng_py, rng_np)
        black = make_player(spec["black"], rng_py, rng_np)
        gen = match_game(white, black, opening=spec["opening"], max_plies=spec["max_plies"],
                         reuse_tree=spec["reuse_tree"])
        return gen, (lambda r: r)
    raise ValueError(f"Type de partie inconnu : {spec['type']}")


def main():
    conn = Client(sys.argv[1], family="AF_UNIX", authkey=bytes.fromhex(os.environ["CHESS_RL_AUTHKEY"]))
    try:
        serve(conn)
    finally:
        close_engines()   # moteurs UCI éventuels (evaluate_elo.py)
        conn.close()


def serve(conn):
    """Boucle de service : une réponse au serveur pour chaque message reçu, jusqu'à "stop"."""
    init = conn.recv()
    rng_py = random.Random(init["seed"])
    rng_np = np.random.RandomState(init["seed"] % (2 ** 32))

    games = {}       # gid -> [générateur, demande en attente, post-traitement]
    sent = {}        # dernier lot envoyé, par réseau (pour répartir les résultats)
    finished = []

    def advance(gid, value):
        gen = games[gid][0]
        try:
            games[gid][1] = gen.send(value)
        except StopIteration as stop:
            finished.append((gid, games[gid][2](stop.value)))
            del games[gid]

    while True:
        msg = conn.recv()
        if msg == "stop":
            break
        try:
            for net, (legal, values) in msg["results"].items():
                gids, counts, _, _, lengths = sent[net]
                results = unpack_results(legal, values, lengths)
                pos = 0
                for gid, count in zip(gids, counts):
                    advance(gid, results[pos:pos + count])
                    pos += count
            for gid, spec in msg["new"]:
                gen, post = make_game(spec, rng_py, rng_np)
                games[gid] = [gen, None, post]
                advance(gid, None)
            # Demandes de toutes les parties, empaquetées par réseau : (gids, nombre par partie, lot)
            by_net = {}
            for gid, (_, req, _) in games.items():
                gids, counts, items = by_net.setdefault(req[1], ([], [], []))
                gids.append(gid)
                counts.append(len(req[2]))
                items.extend(req[2])
            batches = {net: (gids, counts, *pack_items(items)) for net, (gids, counts, items) in by_net.items()}
            sent = batches
            conn.send({"batches": batches, "finished": finished})
            finished = []
        except Exception:
            conn.send({"error": traceback.format_exc()})
            break


if __name__ == "__main__":
    if os.environ.get("CHESS_RL_PROFILE_DIR"):   # diagnostic : profil cProfile de chaque worker
        import cProfile
        cProfile.run("main()", os.path.join(os.environ["CHESS_RL_PROFILE_DIR"], f"worker_{os.getpid()}.prof"))
    else:
        main()
