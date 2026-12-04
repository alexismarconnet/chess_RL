"""
Mesures de qualité d'un réseau : positions de shards (supervisé : policy, value, coups illégaux,
symétrie Blancs/Noirs) et positions de self-play avec leurs cibles MCTS (RL : evaluate_targets).
Utilisé par train_supervised.py, train.py et tools/run_report.py.

Toutes les mesures sont faites réseau en mode évaluation, avec la même définition pour les positions de
validation et pour un sous-ensemble fixe de positions d'entraînement : l'écart entre les deux mesure le
sur-apprentissage.
"""
import os
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from engine.gpu import decode_compact_torch
from environment.board_encoder import compact_to_board, legal_action_map, mirror_compact


def fixed_subset(arrays, n: int, seed: int):
    """Sous-ensemble fixe (graine `seed`) de `n` positions d'un tuple de tableaux de même longueur, copié en RAM."""
    total = len(arrays[0])
    if n >= total:
        return tuple(np.array(a) for a in arrays)          # copie : les shards sont en mmap, en lecture seule
    idx = np.sort(np.random.default_rng(seed).permutation(total)[:n])
    return tuple(np.asarray(a[idx]) for a in arrays)


def train_subset(data_dir: str, meta: dict, n: int, seed: int):
    """
    Sous-ensemble fixe de `n` positions d'entraînement, réparties sur tous les shards au prorata de leur taille
    (lecture en mmap : seules les positions choisies sont lues).
    """
    from training.shards import load_shard
    sizes = np.array(meta["shard_sizes"], dtype=np.int64)
    total = int(sizes.sum())
    picks = np.sort(np.random.default_rng(seed).permutation(total)[:min(n, total)])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    parts = []
    for k, name in enumerate(meta["train_shards"]):
        local = picks[(picks >= starts[k]) & (picks < starts[k + 1])] - starts[k]
        if len(local):
            parts.append(tuple(np.asarray(a[local]) for a in load_shard(data_dir, name)))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


# ----------------------------------------------------------------------------
# Coups légaux (calculés une fois par sous-ensemble, format CSR : offsets + actions concaténées)
# ----------------------------------------------------------------------------
def _legal_chunk(compacts: np.ndarray):
    out = []
    for c in compacts:
        out.append(np.fromiter(legal_action_map(compact_to_board(c)), dtype=np.int16))
    return out


def legal_actions(compacts: np.ndarray, workers: int = None):
    """(offsets (N+1,) int64, actions int16) des coups légaux de chaque position. Parallèle au-delà de 20 000."""
    compacts = np.asarray(compacts)
    if len(compacts) > 20_000 and (workers is None or workers > 1):
        workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
        chunks = np.array_split(compacts, workers * 8)
        with Pool(workers) as pool:
            lists = [a for part in pool.map(_legal_chunk, chunks) for a in part]
    else:
        lists = _legal_chunk(compacts)
    lengths = np.array([len(a) for a in lists], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    actions = np.concatenate(lists) if lists else np.zeros(0, dtype=np.int16)
    return offsets, actions


def _legal_mask(offsets, actions, start, end, n_actions, device):
    lengths = np.diff(offsets[start:end + 1])
    rows = np.repeat(np.arange(end - start), lengths)
    cols = actions[offsets[start]:offsets[end]].astype(np.int64)
    mask = torch.zeros(end - start, n_actions, dtype=torch.bool, device=device)
    mask[torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)] = True
    return mask


# ----------------------------------------------------------------------------
# Mesures
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_positions(net, compact, action, z, legal, device, batch_size: int = 1024, amp: bool = False) -> dict:
    """
    Mesures sur des positions (compact (N, 17), coup joué (N,), résultat z (N,) vu du joueur au trait) :
    - policy_loss : entropie croisée sur toutes les actions (même définition que la perte d'entraînement) ;
      perplexity = exp(policy_loss) ;
    - top1, top3 : le coup joué est-il le premier / parmi les 3 premiers coups LÉGAUX de la policy ;
    - illegal_mass : probabilité moyenne donnée aux coups illégaux ;
    - value_mse ; value_mse_zero : MSE de la prédiction constante 0 (référence « ne sait rien ») ;
      value_r2 : 1 - MSE / variance de z (0 = pas mieux que la moyenne, 1 = parfait).
    `legal` : (offsets, actions) de legal_actions(compact).
    """
    device = torch.device(device)
    was_training = net.training
    net.eval()
    offsets, legal_acts = legal
    n = len(z)
    sums = torch.zeros(8, dtype=torch.float64, device=device)
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        states = decode_compact_torch(np.ascontiguousarray(compact[i:j]), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits, values = net(states)
        logits = logits.float()
        v = values.float().squeeze(1)
        a = torch.from_numpy(np.asarray(action[i:j], dtype=np.int64)).to(device)
        zt = torch.from_numpy(np.asarray(z[i:j], dtype=np.float32)).to(device)
        logp = F.log_softmax(logits, dim=1)
        rows = torch.arange(j - i, device=device)
        mask = _legal_mask(offsets, legal_acts, i, j, logits.shape[1], device)
        legal_mass = (logp.exp() * mask).sum(1)
        top = logits.masked_fill(~mask, float("-inf")).topk(min(3, logits.shape[1]), dim=1).indices
        sums += torch.stack([
            -logp[rows, a].sum(),
            (top[:, 0] == a).sum(),
            (top == a[:, None]).any(1).sum(),
            (1 - legal_mass).sum(),
            ((v - zt) ** 2).sum(),
            zt.sum(),
            (zt ** 2).sum(),
            torch.tensor(float(j - i), device=device),
        ]).double()
    if was_training:
        net.train()
    s = sums.tolist()
    count = max(1.0, s[7])
    mean_z, mean_z2 = s[5] / count, s[6] / count
    var_z = mean_z2 - mean_z ** 2
    mse = s[4] / count
    policy_loss = s[0] / count
    return {
        "n": int(s[7]),
        "policy_loss": policy_loss,
        "perplexity": float(np.exp(min(policy_loss, 50.0))),
        "top1": s[1] / count,
        "top3": s[2] / count,
        "illegal_mass": s[3] / count,
        "value_mse": mse,
        "value_mse_zero": mean_z2,
        "value_r2": 1.0 - mse / var_z if var_z > 0 else float("nan"),
    }


@torch.no_grad()
def predict_values(net, compact, device, batch_size: int = 1024, amp: bool = False) -> np.ndarray:
    device = torch.device(device)
    was_training = net.training
    net.eval()
    out = []
    for i in range(0, len(compact), batch_size):
        states = decode_compact_torch(np.ascontiguousarray(compact[i:i + batch_size]), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            _, values = net(states)
        out.append(values.float().squeeze(1).cpu().numpy())
    if was_training:
        net.train()
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def symmetry(net, compact, device, batch_size: int = 1024, amp: bool = False) -> dict:
    """
    Écart de la value entre chaque position et son miroir couleurs inversées (même position vue de l'autre camp).
    Avec l'encodage v2, seul le plan couleur diffère : un écart nul signifie que le réseau juge pareil quel que
    soit le camp. Renvoie {n, value_gap_mean, value_gap_max}.
    """
    v1 = predict_values(net, compact, device, batch_size, amp)
    v2 = predict_values(net, mirror_compact(np.asarray(compact)), device, batch_size, amp)
    gap = np.abs(v1 - v2)
    return {"n": int(len(gap)), "value_gap_mean": float(gap.mean()) if len(gap) else float("nan"),
            "value_gap_max": float(gap.max()) if len(gap) else float("nan")}


@torch.no_grad()
def evaluate_targets(net, compact, pi_idx, pi_prob, z, device, batch_size: int = 1024, amp: bool = False) -> dict:
    """
    Mesures sur des positions de self-play (RL), avec leurs cibles MCTS : pi creuse (pi_idx (N, K), -1 = vide ;
    pi_prob (N, K)) et résultat z.
    - policy_loss : entropie croisée entre pi et la policy du réseau (même définition que la perte d'entraînement) ;
    - target_entropy : entropie de pi ; search_kl = policy_loss - target_entropy = KL(pi || policy) : ce que la
      recherche MCTS ajoute à la policy brute du réseau (0 = la recherche ne change rien) ;
    - value_mse, value_mse_zero (référence « toujours 0 »), value_r2 comme evaluate_positions.
    """
    device = torch.device(device)
    was_training = net.training
    net.eval()
    n = len(z)
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        states = decode_compact_torch(np.ascontiguousarray(compact[i:j]), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits, values = net(states)
        logp = F.log_softmax(logits.float(), dim=1)
        v = values.float().squeeze(1)
        idx = torch.from_numpy(np.asarray(pi_idx[i:j], dtype=np.int64)).to(device)
        prob = torch.from_numpy(np.asarray(pi_prob[i:j], dtype=np.float32)).to(device)
        valid = idx >= 0
        prob = torch.where(valid, prob, torch.zeros_like(prob))
        prob = prob / prob.sum(1, keepdim=True).clamp_min(1e-12)
        lp = logp.gather(1, idx.clamp_min(0))
        zt = torch.from_numpy(np.asarray(z[i:j], dtype=np.float32)).to(device)
        sums += torch.stack([
            -(prob * lp).sum(),
            -(prob * torch.log(prob.clamp_min(1e-12))).sum(),
            ((v - zt) ** 2).sum(),
            zt.sum(),
            (zt ** 2).sum(),
        ]).double()
    if was_training:
        net.train()
    s = sums.tolist()
    count = max(1, n)
    mse, mean_z, mean_z2 = s[2] / count, s[3] / count, s[4] / count
    var_z = mean_z2 - mean_z ** 2
    return {"n": int(n), "policy_loss": s[0] / count, "target_entropy": s[1] / count,
            "search_kl": (s[0] - s[1]) / count, "value_mse": mse,
            "value_mse_zero": mean_z2, "value_r2": 1.0 - mse / var_z if var_z > 1e-12 else float("nan")}


def sparse_targets(positions, max_moves: int = 96):
    """Positions de self-play [(compact, (indices, probabilités), z)] -> (compact, pi_idx, pi_prob, z) en tableaux."""
    n = len(positions)
    k = min(max_moves, max([len(p[1][0]) for p in positions] or [1]))
    compact = np.zeros((n, len(positions[0][0]) if n else 17), dtype=np.int64)
    pi_idx = np.full((n, k), -1, dtype=np.int64)
    pi_prob = np.zeros((n, k), dtype=np.float32)
    z = np.zeros(n, dtype=np.float32)
    for r, (c, (idx, probs), val) in enumerate(positions):
        idx, probs = np.asarray(idx), np.asarray(probs, dtype=np.float32)
        if len(idx) > k:
            keep = np.argsort(-probs, kind="stable")[:k]
            idx, probs = idx[keep], probs[keep]
        compact[r] = c
        pi_idx[r, :len(idx)] = idx
        pi_prob[r, :len(idx)] = probs
        z[r] = val
    return compact, pi_idx, pi_prob, z
