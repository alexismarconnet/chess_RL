"""
Enregistrement d'une run d'entraînement dans reports/<nom>/metrics.jsonl (une ligne JSON par événement, en ajout :
l'historique survit aux reprises). Lu par tools/run_report.py pour construire le rapport.

Événements (champ "type") :
- "launch"   : fiche d'identité au lancement (et à chaque reprise) ; champ "kind" : "supervised" ou "rl" ;
- "train"    : courbes d'optimisation, tous les `interval` pas (RL : une ligne par itération, step = itération) ;
- "val"      : (supervisé) validation périodique (validation, sous-ensemble d'entraînement, symétrie) ;
- "iteration": (RL) self-play, positions neuves, gating, évaluation, étalon Elite, temps par phase ;
- "elite"    : (RL) étalon Elite du modèle de départ (référence de l'étalon) ;
- "stop"     : fin d'un lancement (cause, pas atteint) ;
- "final"    : (supervisé) validation complète du modèle final et du meilleur ;
- "elo"      : Elo contre Stockfish (RL : champ "role" = "start" ou "best").
Les valeurs sont cumulées sur le GPU et lues une seule fois par intervalle (pas de synchronisation par pas).
"""
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import numpy as np
import torch

PARAM_GROUPS = ("trunk", "policy", "value")


def param_group(name: str) -> str:
    """Partie du réseau d'un paramètre : tête policy, tête value, ou tronc commun."""
    name = name.removeprefix("_orig_mod.")
    if name.startswith("policy"):
        return "policy"
    if name.startswith("value"):
        return "value"
    return "trunk"


def file_md5(path: str):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_info(repo: str = None) -> dict:
    repo = repo or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=repo, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    changed = [line[3:] for line in run("status", "--porcelain", "--untracked-files=all").splitlines() if line]
    return {"commit": commit or None, "uncommitted_changes": len(changed), "changed_files": changed[:50]}


def environment_info(device) -> dict:
    device = torch.device(device)
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "device": device.type}
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 2 ** 30, 1))
    return info


def count_parameters(net) -> dict:
    counts = {g: 0 for g in PARAM_GROUPS}
    for name, p in getattr(net, "_orig_mod", net).named_parameters():
        counts[param_group(name)] += p.numel()
    counts["total"] = sum(counts.values())
    return counts


def read_events(path: str) -> list:
    """Événements d'un metrics.jsonl (lignes illisibles ignorées : une coupure brutale peut tronquer la dernière)."""
    events = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return events


def _clean(obj):
    """Valeurs JSON strictes : nan / inf -> None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


class RunRecorder:
    def __init__(self, report_dir: str, net, device, interval: int = 100, clip_norm: float = 1.0):
        self.dir = report_dir
        self.path = os.path.join(report_dir, "metrics.jsonl")
        os.makedirs(report_dir, exist_ok=True)
        self.net = getattr(net, "_orig_mod", net)
        self.device = torch.device(device)
        self.interval = interval
        self.clip_norm = clip_norm
        self.groups = {g: [] for g in PARAM_GROUPS}
        for name, p in self.net.named_parameters():
            self.groups[param_group(name)].append(p)
        self._reset()
        self._update = None          # ratios mise à jour / poids du dernier pas échantillonné (tenseurs)
        self._snapshot = None

    # -- écriture -------------------------------------------------------------
    def log(self, event_type: str, **fields):
        record = {"type": event_type, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **fields}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_clean(record), ensure_ascii=False) + "\n")

    def launch(self, args, meta: dict = None, init_from: str = None, resumed_step: int = None,
               total_steps: int = None, kind: str = "supervised", **extra):
        """Fiche d'identité, écrite à chaque lancement. `kind` : "supervised" ou "rl" (choisit le rapport)."""
        self.t_launch = time.monotonic()
        data = None
        if meta is not None:
            data = {k: meta.get(k) for k in ("games", "train_games", "val_games", "train_positions", "val_positions",
                                             "encoding_version", "rejected", "rejected_terminations", "sources")}
        self.log("launch", kind=kind, command=" ".join([os.path.basename(sys.executable)] + sys.argv),
                 args={k: v for k, v in sorted(vars(args).items())}, git=git_info(),
                 environment=environment_info(self.device), parameters=count_parameters(self.net),
                 architecture={"blocks": len(getattr(self.net, "res_blocks", [])),
                               "channels": self.net.conv_in.out_channels},
                 data=data, init_from=init_from, init_from_md5=file_md5(init_from),
                 start_step=resumed_step or 0, total_steps=total_steps, **extra)

    def start_interval(self):
        """Repart de zéro pour la mesure de vitesse de l'intervalle en cours (RL : début de la phase d'entraînement)."""
        self.t_interval = time.monotonic()

    # -- courbes d'optimisation ------------------------------------------------
    def _reset(self):
        z = lambda: torch.zeros((), dtype=torch.float64, device=self.device)  # noqa: E731
        self.acc = {k: z() for k in ("p", "v", "p2", "grad", "grad_max", "clipped", "skipped", "finite")}
        self.n = 0
        self.t_interval = time.monotonic()

    def step(self, policy_loss, value_loss, grad_norm):
        """Après chaque pas : pertes du lot et norme du gradient (renvoyée par clip_grad_norm_), sans synchro."""
        g = grad_norm.detach().double()
        finite = torch.isfinite(g)
        g0 = torch.where(finite, g, torch.zeros_like(g))
        p = policy_loss.detach().double()
        a = self.acc
        a["p"] += p
        a["p2"] += p * p
        a["v"] += value_loss.detach().double()
        a["grad"] += g0
        a["grad_max"] = torch.maximum(a["grad_max"], g0)
        a["clipped"] += (g0 > self.clip_norm).double()
        a["skipped"] += (~finite).double()
        a["finite"] += finite.double()
        self.n += 1

    def wants_update_sample(self, step: int) -> bool:
        """Vrai au dernier pas de chaque intervalle : on y mesure la taille de la mise à jour des poids."""
        return (step + 1) % self.interval == 0

    @torch.no_grad()
    def before_update(self):
        self._snapshot = {g: [p.detach().clone() for p in ps] for g, ps in self.groups.items()}

    @torch.no_grad()
    def after_update(self):
        """Ratio ‖Δw‖ / ‖w‖ de ce pas, par partie du réseau (tenseurs, lus au prochain flush)."""
        if self._snapshot is None:
            return
        out = {}
        for g, ps in self.groups.items():
            if not ps:
                continue
            delta = torch.sqrt(sum(((p.detach().float() - s.float()) ** 2).sum() for p, s in zip(ps, self._snapshot[g])))
            norm = torch.sqrt(sum((s.float() ** 2).sum() for s in self._snapshot[g]))
            out[g] = (delta / norm.clamp_min(1e-12), norm)
        self._update = out
        self._snapshot = None

    def maybe_flush(self, step: int, lr: float, batch_size: int, epoch: int, force: bool = False, **extra):
        """Écrit une ligne "train" tous les `interval` pas (ou si `force` : le RL écrit une ligne par itération)."""
        if self.n == 0 or (not force and self.n < self.interval):
            return
        a = {k: v.item() for k, v in self.acc.items()}
        n = self.n
        mean_p = a["p"] / n
        elapsed = max(time.monotonic() - self.t_interval, 1e-9)
        fields = dict(step=step, epoch=epoch, lr=lr, steps=n, policy_loss=mean_p, value_loss=a["v"] / n,
                      policy_loss_std=math.sqrt(max(a["p2"] / n - mean_p ** 2, 0.0)),
                      grad_norm_mean=a["grad"] / max(a["finite"], 1), grad_norm_max=a["grad_max"],
                      clip_fraction=a["clipped"] / n, skipped_steps=int(a["skipped"]),
                      positions_per_s=n * batch_size / elapsed, **extra)
        if self._update:
            fields["update_ratio"] = {g: r.item() for g, (r, _) in self._update.items()}
            fields["weight_norm"] = {g: w.item() for g, (_, w) in self._update.items()}
            self._update = None
        if self.device.type == "cuda":
            fields["gpu_memory_max_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        self.log("train", **fields)
        self._reset()

    def stop(self, step: int, reason: str):
        self.log("stop", step=step, reason=reason,
                 seconds=time.monotonic() - getattr(self, "t_launch", time.monotonic()))
