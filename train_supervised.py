import argparse
import os
import random
import numpy as np
import torch
import torch.optim as optim
import chess
import chess.pgn
from models import ChessNet, save_weights, load_weights
from environment.board_encoder import NUM_ACTIONS, board_to_tensor, move_to_action
from training.losses import compute_losses, policy_top1_accuracy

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


def train_supervised():
    parser = argparse.ArgumentParser(description="Pré-entraînement supervisé de l'agent d'échecs à partir de PGN.")
    parser.add_argument("--pgn_path", type=str, default=DEFAULT_PGN_PATH, help="Chemin vers le fichier PGN.")
    parser.add_argument("--save_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin de sauvegarde du modèle.")
    parser.add_argument("--epochs", type=int, default=3, help="Nombre d'époques.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage.")
    parser.add_argument("--batch_size", type=int, default=256, help="Taille des mini-lots.")
    parser.add_argument("--shuffle_buffer", type=int, default=50_000, help="Positions accumulées puis mélangées avant d'entraîner.")
    parser.add_argument("--max_games", type=int, default=None, help="Nombre max de parties lues par époque.")
    parser.add_argument("--val_fraction", type=float, default=0.02, help="Fraction des parties réservée à la validation.")
    parser.add_argument("--max_val_positions", type=int, default=20_000, help="Positions de validation max.")
    parser.add_argument("--fresh", action="store_true", help="Ignorer le modèle existant et repartir de zéro.")
    parser.add_argument("--seed", type=int, default=0, help="Graine aléatoire.")
    args = parser.parse_args()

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
