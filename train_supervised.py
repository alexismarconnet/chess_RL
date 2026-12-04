import argparse
import csv
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.optim as optim
import chess
import chess.pgn
from models import ChessNet, save_weights, load_weights, infer_arch, read_state_dict
from environment.board_encoder import NUM_ACTIONS, board_to_tensor, move_to_action
from engine.gpu import decode_compact_torch
from engine.progress import Progress, format_duration
from training.losses import compute_losses, policy_top1_accuracy
from training.shards import load_shard, read_meta

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"
DEFAULT_PGN_PATH = "data/games.pgn"
VALID_RESULTS = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def iter_games(pgn_path: str, max_games: int = None):
    """Itère sur (indice, partie) du fichier PGN."""
    with open(pgn_path, encoding="utf-8", errors="ignore") as pgn_file:
        idx = 0
        while max_games is None or idx < max_games:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break
            yield idx, game
            idx += 1


def game_positions(game):
    """
    Produit (état, indice du coup joué, z) pour chaque position de la partie.
    Les parties sans résultat définitif ("*", etc.) sont ignorées. z est vu du joueur au trait.
    """
    result = VALID_RESULTS.get(game.headers.get("Result", "*"))
    if result is None:
        return
    board = game.board()
    for move in game.mainline_moves():
        if move not in board.legal_moves:
            return
        z = result if board.turn == chess.WHITE else -result
        yield board_to_tensor(board), move_to_action(move), z
        board.push(move)


def to_tensors(samples, device):
    states = torch.from_numpy(np.stack([s[0] for s in samples])).to(device)
    pi = torch.zeros(len(samples), NUM_ACTIONS, device=device)
    pi[torch.arange(len(samples)), torch.tensor([s[1] for s in samples])] = 1.0
    z = torch.tensor([s[2] for s in samples], dtype=torch.float32, device=device).unsqueeze(1)
    return states, pi, z


def train_on(net, optimizer, samples, batch_size, device, rng: random.Random):
    """Mélange `samples` et effectue une passe de descente de gradient (dernier lot partiel inclus)."""
    rng.shuffle(samples)
    net.train()
    sum_p = sum_v = 0.0
    n_batches = 0
    for i in range(0, len(samples), batch_size):
        states, pi, z = to_tensors(samples[i:i + batch_size], device)
        policy_loss, value_loss, _ = compute_losses(net, states, pi, z)
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()
        sum_p += policy_loss.item()
        sum_v += value_loss.item()
        n_batches += 1
    return sum_p, sum_v, n_batches


@torch.no_grad()
def evaluate(net, samples, batch_size, device):
    """Pertes moyennes et précision top-1 de la policy sur un jeu de validation."""
    net.eval()
    tot_p = tot_v = tot_acc = 0.0
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        states, pi, z = to_tensors(chunk, device)
        policy_loss, value_loss, logits = compute_losses(net, states, pi, z)
        tot_p += policy_loss.item() * len(chunk)
        tot_v += value_loss.item() * len(chunk)
        tot_acc += policy_top1_accuracy(logits, pi) * len(chunk)
    n = max(1, len(samples))
    return tot_p / n, tot_v / n, tot_acc / n


# ======================================================================
# Mode --data_dir : shards préparés par tools/prepare_supervised.py
# ======================================================================
CONFIG_KEYS = ("data_dir", "blocks", "channels", "epochs", "batch_size", "lr", "warmup_steps", "mix_shards", "seed")


class ShardStream:
    """
    Ordre de passage déterministe (donc reproductible après --resume) :
    époque -> groupes de `mix` shards tirés au hasard -> lots tirés au hasard dans le groupe.
    Seul le groupe en cours est en RAM (environ 140 octets par position).
    """
    def __init__(self, data_dir: str, meta: dict, mix: int, batch_size: int, seed: int):
        self.data_dir = data_dir
        self.names = meta["train_shards"]
        self.sizes = meta["shard_sizes"]
        self.mix = max(1, mix)
        self.batch_size = batch_size
        self.seed = seed

    def groups(self, epoch: int):
        order = np.random.default_rng([self.seed, epoch]).permutation(len(self.names))
        return [order[i:i + self.mix] for i in range(0, len(order), self.mix)]

    def n_batches(self, group) -> int:
        return -(-sum(self.sizes[s] for s in group) // self.batch_size)

    def steps_per_epoch(self, epoch: int) -> int:
        return sum(self.n_batches(g) for g in self.groups(epoch))

    def load(self, epoch: int, gi: int, group):
        """(compact, action, z) du groupe, en RAM, et l'ordre de passage de ses positions."""
        parts = [load_shard(self.data_dir, self.names[s]) for s in group]
        arrays = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
        perm = np.random.default_rng([self.seed, epoch, gi]).permutation(len(arrays[0]))
        return arrays, perm


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    """Montée linéaire sur `warmup` pas, puis décroissance cosinus jusqu'à 2 % de `base_lr`."""
    warm = min(1.0, (step + 1) / max(1, warmup))
    progress = min(1.0, step / max(1, total))
    return base_lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))


def batch_tensors(compact, action, z, device):
    """Lot de shards -> (états, pi one-hot, z) sur `device` ; le décodage des positions se fait sur le device."""
    states = decode_compact_torch(np.ascontiguousarray(compact), device)
    a = torch.from_numpy(action.astype(np.int64)).to(device)
    pi = torch.zeros(len(a), NUM_ACTIONS, device=device)
    pi[torch.arange(len(a), device=device), a] = 1.0
    zt = torch.from_numpy(z.astype(np.float32)).to(device).unsqueeze(1)
    return states, pi, zt


@torch.no_grad()
def evaluate_shard(net, val, batch_size, device, amp: bool):
    net.eval()
    tot_p = tot_v = tot_acc = 0.0
    n = len(val[0])
    for i in range(0, n, batch_size):
        states, pi, z = batch_tensors(*(arr[i:i + batch_size] for arr in val), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            policy_loss, value_loss, logits = compute_losses(net, states, pi, z)
        k = len(z)
        tot_p += policy_loss.item() * k
        tot_v += value_loss.item() * k
        tot_acc += policy_top1_accuracy(logits.float(), pi) * k
    net.train()
    return tot_p / max(1, n), tot_v / max(1, n), tot_acc / max(1, n)


def ckpt_path_for(save_path: str) -> str:
    return os.path.splitext(save_path)[0] + ".ckpt"


def _clear_line():
    if sys.stdout.isatty():
        sys.stdout.write("\r\x1b[K")


def train_from_shards(args):
    """Entraînement supervisé sur shards ; renvoie le dernier résultat de validation (ou None)."""
    if not args.save_path:
        print("Erreur : --save_path est obligatoire avec --data_dir (ex : saved_models/supervised_elite.pt).")
        return None
    ckpt_path = ckpt_path_for(args.save_path)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = None
    if args.resume:
        if args.init_from:
            print("Erreur : --resume et --init_from sont incompatibles.")
            return None
        if not os.path.exists(ckpt_path):
            print(f"Erreur : rien à reprendre, '{ckpt_path}' n'existe pas.")
            return None
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        for key in CONFIG_KEYS:   # la reprise garde exactement les réglages du premier lancement
            setattr(args, key, ckpt["config"][key])
    elif os.path.exists(ckpt_path) or os.path.exists(args.save_path):
        print(f"Erreur : '{args.save_path}' ou '{ckpt_path}' existe déjà. Utilisez --resume pour reprendre, "
              f"ou un autre --save_path.")
        return None
    if args.epochs is None:
        args.epochs = 2
    if args.batch_size is None:
        args.batch_size = 1024

    meta = read_meta(args.data_dir)
    if not meta["train_shards"]:
        print(f"Erreur : aucun shard d'entraînement dans '{args.data_dir}'.")
        return None
    torch.manual_seed(args.seed)
    amp = device.type == "cuda" and args.fp16
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.init_from:
        arch = infer_arch(read_state_dict(args.init_from, device="cpu"))
        args.blocks, args.channels = arch["num_blocks"], arch["hidden_dim"]
    net = ChessNet(num_blocks=args.blocks, hidden_dim=args.channels).to(device)
    if args.init_from:
        load_weights(net, args.init_from, device=device)
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    stream = ShardStream(args.data_dir, meta, args.mix_shards, args.batch_size, args.seed)
    total_steps = sum(stream.steps_per_epoch(e) for e in range(args.epochs))
    step, position = 0, (0, 0, 0)
    if ckpt is not None:
        net.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, position = ckpt["step"], tuple(ckpt["position"])
    start_step = step

    # Validation : sous-ensemble fixe du shard "val", copié en RAM
    val = None
    if meta.get("val_positions", 0) and args.max_val_positions > 0:
        full = load_shard(args.data_dir, "val")
        idx = np.sort(np.random.default_rng(0).permutation(len(full[0]))[:args.max_val_positions])
        val = tuple(np.asarray(arr[idx]) for arr in full)

    os.makedirs("logs", exist_ok=True)
    csv_path = os.path.join("logs", f"supervised_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["time", "step", "epoch", "lr", "train_p", "train_v", "val_p", "val_v", "val_acc"])

    print("=== SUPERVISÉ SUR SHARDS ===")
    print(f"Données : {args.data_dir} | {meta['train_positions']:,} positions d'entraînement "
          f"({meta['games']:,} parties), {0 if val is None else len(val[0]):,} de validation".replace(",", " "))
    print(f"Réseau : {args.blocks} blocs x {args.channels} canaux"
          + (f" (depuis {args.init_from})" if args.init_from else "") + f" | {device.type.upper()}"
          + (" fp16" if amp else ""))
    print(f"{args.epochs} époque(s), lots de {args.batch_size}, lr {args.lr:g} | {total_steps:,} pas".replace(",", " ")
          + (f" | reprise au pas {step:,}".replace(",", " ") if ckpt is not None else ""))
    print(f"Sauvegardes : '{args.save_path}' et '{ckpt_path}' toutes les {args.save_every_minutes:g} min | log : {csv_path}")

    sums = torch.zeros(2, device=device)   # pertes P et V cumulées depuis la dernière sauvegarde (sans synchro GPU)
    n_since = 0
    t_launch = time.monotonic()
    last_val = None

    def epoch_of(pos):
        return pos[0] + 1

    def extra(_):
        elapsed = time.monotonic() - t_launch
        parts = [f"pas {step:,}/{total_steps:,}".replace(",", " "), f"époque {epoch_of(position)}/{args.epochs}"]
        if n_since:
            p, v = (sums / n_since).tolist()
            parts.append(f"loss P {p:.3f} V {v:.3f}")
        parts.append(f"{(step - start_step) * args.batch_size / max(elapsed, 1e-9):,.0f} pos/s".replace(",", " "))
        return " | ".join(parts)

    def save(final: bool = False):
        nonlocal n_since, last_val
        train_p, train_v = (sums / n_since).tolist() if n_since else (float("nan"), float("nan"))
        sums.zero_()
        n_since = 0
        val_res = evaluate_shard(net, val, args.batch_size, device, amp) if val is not None else (float("nan"),) * 3
        last_val = val_res
        save_weights(net, args.save_path)
        tmp = ckpt_path + ".tmp"
        torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "position": list(position), "total_steps": total_steps,
                    "config": {k: getattr(args, k) for k in CONFIG_KEYS}}, tmp)
        os.replace(tmp, ckpt_path)
        lr = optimizer.param_groups[0]["lr"]
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), step, epoch_of(position), f"{lr:.3g}",
                                    f"{train_p:.4f}", f"{train_v:.4f}", *(f"{x:.4f}" for x in val_res)])
        _clear_line()
        print(f"Pas {step:,}/{total_steps:,} | train P {train_p:.4f} V {train_v:.4f} | "
              f"val P {val_res[0]:.4f} V {val_res[1]:.4f} top-1 {val_res[2]:.3f} | lr {lr:.2e} "
              f"--> {'sauvegarde finale' if final else 'sauvegardé'}".replace(",", " "))

    net.train()
    last_save = time.monotonic()
    interrupted = False
    bar = Progress("Supervisé", total_steps - start_step, extra=extra, unit="pas")
    try:
        for epoch in range(position[0], args.epochs):
            groups = stream.groups(epoch)
            for gi in range(position[1] if epoch == position[0] else 0, len(groups)):
                first_batch = position[2] if (epoch, gi) == position[:2] else 0
                if first_batch >= stream.n_batches(groups[gi]):
                    position = (epoch, gi + 1, 0)
                    continue
                (compact, action, z), perm = stream.load(epoch, gi, groups[gi])
                for bi in range(first_batch, stream.n_batches(groups[gi])):
                    idx = np.sort(perm[bi * args.batch_size:(bi + 1) * args.batch_size])
                    states, pi, zt = batch_tensors(compact[idx], action[idx], z[idx], device)
                    for group in optimizer.param_groups:
                        group["lr"] = lr_at(step, total_steps, args.lr, args.warmup_steps)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        policy_loss, value_loss, _ = compute_losses(net, states, pi, zt)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(policy_loss + value_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    sums += torch.stack([policy_loss.detach().float(), value_loss.detach().float()])
                    n_since += 1
                    step += 1
                    position = (epoch, gi, bi + 1)
                    bar(step - start_step)
                    if time.monotonic() - last_save >= args.save_every_minutes * 60:
                        save()
                        last_save = time.monotonic()
                position = (epoch, gi + 1, 0)
            position = (epoch + 1, 0, 0)
            if epoch + 1 < args.epochs:
                save()
                last_save = time.monotonic()
    except KeyboardInterrupt:
        interrupted = True
    bar.close()
    save(final=True)
    if interrupted:
        print(f"Interrompu au pas {step:,}/{total_steps:,}. Pour reprendre : "
              f"python train_supervised.py --data_dir {args.data_dir} --save_path {args.save_path} --resume".replace(",", " "))
    else:
        print(f"=== TERMINÉ : {step:,} pas en {format_duration(time.monotonic() - t_launch)} ===".replace(",", " "))
    return last_val


# ======================================================================
# Point d'entrée
# ======================================================================
def build_parser():
    parser = argparse.ArgumentParser(description="Pré-entraînement supervisé de l'agent d'échecs (PGN ou shards).")
    parser.add_argument("--pgn_path", type=str, default=DEFAULT_PGN_PATH, help="Chemin vers le fichier PGN.")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Dossier de shards (tools/prepare_supervised.py) : remplace --pgn_path.")
    parser.add_argument("--save_path", type=str, default=None,
                        help=f"Chemin de sauvegarde du modèle (défaut en mode PGN : {DEFAULT_MODEL_PATH} ; obligatoire avec --data_dir).")
    parser.add_argument("--epochs", type=int, default=None, help="Nombre d'époques (défaut : 3 en PGN, 2 avec --data_dir).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage (maximal avec --data_dir).")
    parser.add_argument("--batch_size", type=int, default=None, help="Taille des mini-lots (défaut : 256 en PGN, 1024 avec --data_dir).")
    parser.add_argument("--shuffle_buffer", type=int, default=50_000, help="PGN : positions accumulées puis mélangées avant d'entraîner.")
    parser.add_argument("--max_games", type=int, default=None, help="PGN : nombre max de parties lues par époque.")
    parser.add_argument("--val_fraction", type=float, default=0.02, help="PGN : fraction des parties réservée à la validation.")
    parser.add_argument("--max_val_positions", type=int, default=20_000, help="Positions de validation max.")
    parser.add_argument("--fresh", action="store_true", help="PGN : ignorer le modèle existant et repartir de zéro.")
    parser.add_argument("--seed", type=int, default=0, help="Graine aléatoire.")
    # Mode --data_dir
    parser.add_argument("--blocks", type=int, default=8, help="Shards : blocs résiduels du réseau.")
    parser.add_argument("--channels", type=int, default=128, help="Shards : canaux du réseau.")
    parser.add_argument("--init_from", type=str, default=None, help="Shards : poids de départ (sinon réseau neuf).")
    parser.add_argument("--resume", action="store_true", help="Shards : reprendre depuis le .ckpt de --save_path.")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Shards : pas de montée du lr.")
    parser.add_argument("--mix_shards", type=int, default=4, help="Shards : nombre de shards mélangés ensemble.")
    parser.add_argument("--save_every_minutes", type=float, default=20, help="Shards : intervalle entre deux sauvegardes.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Shards : précision mixte (GPU).")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu (défaut : cuda si disponible).")
    return parser


def train_supervised(argv=None):
    args = build_parser().parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    if args.data_dir:
        return train_from_shards(args)
    args.save_path = args.save_path or DEFAULT_MODEL_PATH
    args.epochs = args.epochs or 3
    args.batch_size = args.batch_size or 256

    if not os.path.exists(args.pgn_path):
        print(f"Erreur : fichier PGN introuvable à l'emplacement '{args.pgn_path}'.")
        print("Placez un fichier PGN de parties (ex : data/games.pgn) ou utilisez --pgn_path.")
        return

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    print("=== DÉMARRAGE DU PRÉ-ENTRAÎNEMENT SUPERVISÉ ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Calculateur : {device.type.upper()}")

    net = ChessNet().to(device)
    if os.path.exists(args.save_path) and not args.fresh:
        try:
            load_weights(net, args.save_path, device=device)
            print(f"Modèle existant chargé depuis '{args.save_path}'.")
        except RuntimeError as e:
            print(f"Impossible de charger le modèle existant, création d'un nouveau.\n{e}")
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    val_every = round(1 / args.val_fraction) if args.val_fraction > 0 else 0
    val_samples = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Époque [{epoch}/{args.epochs}] ---")
        sum_p = sum_v = 0.0
        n_batches = 0
        buffer = []
        games_read = 0

        for game_idx, game in iter_games(args.pgn_path, args.max_games):
            games_read += 1
            is_val = val_every > 0 and game_idx % val_every == val_every - 1
            if is_val:
                if epoch == 1 and len(val_samples) < args.max_val_positions:
                    val_samples.extend(game_positions(game))
                continue

            buffer.extend(game_positions(game))
            if len(buffer) >= args.shuffle_buffer:
                p, v, n = train_on(net, optimizer, buffer, args.batch_size, device, rng)
                sum_p, sum_v, n_batches = sum_p + p, sum_v + v, n_batches + n
                buffer = []
                print(f"Parties lues : {games_read:6d} | Lots : {n_batches:6d} | "
                      f"Loss P : {sum_p / n_batches:.4f} V : {sum_v / n_batches:.4f}")

        if buffer:
            p, v, n = train_on(net, optimizer, buffer, args.batch_size, device, rng)
            sum_p, sum_v, n_batches = sum_p + p, sum_v + v, n_batches + n

        if n_batches:
            print(f"Fin d'époque | Parties : {games_read} | Loss P : {sum_p / n_batches:.4f} V : {sum_v / n_batches:.4f}")
        if val_samples:
            vp, vv, acc = evaluate(net, val_samples, args.batch_size, device)
            print(f"Validation ({len(val_samples)} positions) | Loss P : {vp:.4f} V : {vv:.4f} | Précision top-1 : {acc:.3f}")

        save_weights(net, args.save_path)
        print(f"--> Modèle sauvegardé sous '{args.save_path}' (époque {epoch})")

    print("\n=== PRÉ-ENTRAÎNEMENT SUPERVISÉ TERMINÉ ===")


if __name__ == "__main__":
    train_supervised()
