"""
Exécuteur parallèle : le processus principal sert de SERVEUR GPU pour des workers CPU (engine/worker.py).

- Chaque worker fait avancer plusieurs parties à la fois et envoie, en un message, les demandes
  d'évaluation de toutes ses parties.
- Le serveur regroupe les demandes reçues PAR RÉSEAU et les évalue en un seul appel (gros lots),
  puis renvoie à chaque worker ses résultats, et de nouvelles parties quand il a de la place.
- Chaque partie suit exactement la logique de engine/games.py ; seuls l'ordre d'exécution et les
  graines aléatoires (une par worker) diffèrent d'un déroulement séquentiel.
"""
import os
import secrets
import subprocess
import sys
import time
from collections import deque
from multiprocessing.connection import Listener, wait
import torch
import numpy as np
from engine.gpu import FastInference, finish_packed, launch_packed, ticket_ready

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ticket_ready_all(tickets) -> bool:
    return all(ticket_ready(t) for _, t in tickets.values())


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 2))


class ParallelRunner:
    """
    runner = ParallelRunner(workers=8, parallel_games=64)
    results = runner.run(specs, nets={"nom": module torch, ...})   # un résultat par spec, dans l'ordre
    runner.close()
    """
    def __init__(self, workers: int = None, parallel_games: int = 64, seed: int = None, fp16: bool = True,
                 device=None, batch_wait: float = 0.002):
        self.n_workers = workers or default_workers()
        self.per_worker = max(1, -(-parallel_games // self.n_workers))
        self.fp16 = fp16
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_wait = batch_wait
        base_seed = seed if seed is not None else secrets.randbits(31)

        authkey = secrets.token_bytes(16)
        # Socket Unix (pas TCP) : évite les délais de Nagle / ACK retardé sur les petits messages
        self.listener = Listener(family="AF_UNIX", authkey=authkey)
        address = self.listener.address
        env = dict(os.environ, CHESS_RL_AUTHKEY=authkey.hex(),
                   PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.procs = [subprocess.Popen([sys.executable, "-m", "engine.worker", address], cwd=ROOT, env=env)
                      for _ in range(self.n_workers)]
        self.conns = []
        try:
            for wid in range(self.n_workers):
                conn = self.listener.accept()
                conn.send({"seed": base_seed * 1000 + wid})
                self.conns.append(conn)
        except BaseException:
            self.close()
            raise
        self.closed = False

    # ------------------------------------------------------------------
    def run(self, specs, nets: dict, progress=None):
        """
        Joue toutes les parties décrites par `specs` ; renvoie leurs résultats dans l'ordre des specs.
        `progress(parties finies, évaluations réseau)` est appelé souvent (voir engine/progress.py).
        """
        for net in nets.values():
            net.eval()
        if self.fp16 and self.device.type == "cuda":
            # Version d'inférence figée (fp16, BatchNorm fusionnées, CUDA Graphs) pour la durée de la phase :
            # les poids ne changent pas pendant le jeu.
            nets = {name: FastInference(net, self.device) for name, net in nets.items()}
        queue = deque(enumerate(specs))
        results = [None] * len(specs)
        remaining = len(specs)
        n = self.n_workers
        active = [0] * n
        busy = [False] * n

        def send(w, payload):
            new = []
            while queue and active[w] < self.per_worker:
                new.append(queue.popleft())
                active[w] += 1
            if payload or new:
                self.conns[w].send({"results": payload, "new": new})
                busy[w] = True

        for w in range(n):
            send(w, {})

        conn_index = {id(c): w for w, c in enumerate(self.conns)}
        st = self.stats = {"gpu_wait": 0.0, "worker_wait": 0.0, "items": 0, "calls": 0}
        received = {}     # worker -> lots reçus, pas encore lancés sur le GPU
        inflight = None   # (lots en cours de calcul sur le GPU, tickets par réseau)

        def launch(messages):
            """Un seul appel GPU par réseau pour tous les workers reçus (sans attendre le résultat)."""
            by_net = {}   # réseau -> (répartition [(worker, nb actions, nb positions)], compacts, actions, longueurs)
            for w, batches in messages.items():
                for net, (_, _, compacts, actions, lengths) in batches.items():
                    entries, comps, acts, lens = by_net.setdefault(net, ([], [], [], []))
                    entries.append((w, len(actions), len(lengths)))
                    comps.append(compacts)
                    acts.append(actions)
                    lens.append(lengths)
            tickets = {}
            for net, (entries, comps, acts, lens) in by_net.items():
                tickets[net] = (entries, launch_packed(nets[net], self.device, np.concatenate(comps),
                                                       np.concatenate(acts), np.concatenate(lens),
                                                       fp16=self.fp16))
                st["items"] += sum(len(x) for x in lens)
                st["calls"] += 1
            return list(messages), tickets

        def finish(job):
            """Récupère les résultats GPU et répond à chaque worker concerné."""
            workers, tickets = job
            replies = {w: {} for w in workers}
            for net, (entries, ticket) in tickets.items():
                legal, values = finish_packed(ticket)
                pos = apos = 0
                for w, n_act, n_pos in entries:
                    replies[w][net] = (legal[apos:apos + n_act], values[pos:pos + n_pos])
                    pos += n_pos
                    apos += n_act
            for w in workers:
                send(w, replies[w])

        while remaining or inflight or received:
            # 1. Le lot en cours est-il fini ? (ou rien d'autre à attendre) -> réponses, puis lot suivant
            listening = [self.conns[w] for w in range(n) if busy[w] and w not in received
                         and not (inflight and w in inflight[0])]
            if inflight and (ticket_ready_all(inflight[1]) or not listening):
                t0 = time.perf_counter()
                finish(inflight)
                st["gpu_wait"] += time.perf_counter() - t0
                inflight = None
            if inflight is None and received:
                inflight = launch(received)
                received = {}
                continue
            if not remaining and not inflight and not received:
                break

            # 2. Réception des messages des workers (bloquante seulement si le GPU n'a rien à faire)
            listening = [self.conns[w] for w in range(n) if busy[w] and w not in received
                         and not (inflight and w in inflight[0])]
            if not listening:
                continue
            t0 = time.perf_counter()
            ready = wait(listening, timeout=(0.0005 if inflight else None))
            st["worker_wait"] += time.perf_counter() - t0
            for conn in ready:
                w = conn_index[id(conn)]
                msg = conn.recv()
                busy[w] = False
                if "error" in msg:
                    raise RuntimeError(f"Erreur dans le worker {w} :\n{msg['error']}")
                for gid, record in msg["finished"]:
                    results[gid] = record
                    remaining -= 1
                    active[w] -= 1
                if msg["batches"]:
                    received[w] = msg["batches"]
                else:
                    send(w, {})   # plus de partie en cours : nouvelles parties éventuelles
            if progress is not None:
                progress(len(specs) - remaining, st["items"])
        if progress is not None:
            progress(len(specs), st["items"])
        return results

    # ------------------------------------------------------------------
    def close(self):
        if getattr(self, "closed", True) and not getattr(self, "procs", None):
            return
        for conn in getattr(self, "conns", []):
            try:
                conn.send("stop")
                conn.close()
            except Exception:
                pass
        for p in getattr(self, "procs", []):
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        self.procs = []
        self.listener.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------
# Description des parties (specs) envoyées aux workers
# ----------------------------------------------------------------------
def selfplay_spec(net: str, cfg, max_steps: int = 400, temperature_moves: int = 30, random_opening=(2, 4),
                  use_material: bool = False, reuse_tree: bool = False, resign=None, full_fraction: float = 1.0,
                  fast_simulations: int = None, prune: bool = False) -> dict:
    return {"type": "selfplay", "net": net, "cfg": cfg, "max_steps": max_steps,
            "temperature_moves": temperature_moves, "random_opening": tuple(random_opening),
            "use_material": use_material, "reuse_tree": reuse_tree, "resign": resign,
            "full_fraction": full_fraction, "fast_simulations": fast_simulations, "prune": prune}


def mcts_player_spec(net: str, cfg, reuse_tree: bool = True) -> dict:
    """`reuse_tree=False` : ce joueur repart d'un arbre neuf à chaque coup, même si le match réutilise les arbres."""
    return {"kind": "mcts", "net": net, "cfg": cfg, "reuse_tree": reuse_tree}


RANDOM_PLAYER = {"kind": "random"}


def uci_player_spec(cmd, elo: int, movetime: float) -> dict:
    """Moteur UCI (Stockfish) bridé à `elo`, `movetime` secondes par coup ; `cmd` : chemin ou liste d'arguments."""
    return {"kind": "uci", "cmd": cmd, "elo": elo, "movetime": movetime}


def match_spec(white: dict, black: dict, opening=(), max_plies: int = 300, reuse_tree: bool = False) -> dict:
    return {"type": "match", "white": white, "black": black, "opening": list(opening),
            "max_plies": max_plies, "reuse_tree": reuse_tree}


class SequentialRunner:
    """
    Même interface que ParallelRunner, mais joue les parties une par une dans le processus principal
    (aléa : modules random / np.random globaux). Sert au débogage et quand --workers 0.
    """
    def __init__(self, device=None, fp16: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fp16 = fp16
        self.stats = {}

    def run(self, specs, nets: dict, progress=None):
        import random as _random
        from engine.mcts import run_sync
        from engine.worker import make_game
        from engine.gpu import evaluate_items
        for net in nets.values():
            net.eval()

        evals = 0

        def evaluator(net, items):
            nonlocal evals
            evals += len(items)
            if progress is not None:
                progress(len(results), evals)
            return evaluate_items(nets[net], self.device, items, fp16=self.fp16)

        results = []
        for spec in specs:
            gen, post = make_game(spec, _random, np.random)
            results.append(post(run_sync(gen, evaluator)))
            if progress is not None:
                progress(len(results), evals)
        return results

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
