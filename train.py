import argparse
import csv
import os
import random
import time
from datetime import datetime
import numpy as np
import torch
from environment import ChessEnvironment
from agent import MCTSAgent, RandomAgent
from models import clean_state_dict
from training import ReplayBuffer, Trainer
from evaluate import play_match

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"


def checkpoint_path(save_path: str) -> str:
    """Chemin du checkpoint complet (poids + optimiseur + compteur) associé à `save_path`."""
    return os.path.splitext(save_path)[0] + ".ckpt"


def main():
    parser = argparse.ArgumentParser(description="Entraînement AlphaZero (self-play MCTS) de l'agent d'échecs.")
    parser.add_argument("--num_games", type=int, default=20, help="Nombre de parties de self-play.")
    parser.add_argument("--batch_size", type=int, default=256, help="Taille du mini-lot d'entraînement.")
    parser.add_argument("--num_simulations", type=int, default=30, help="Simulations MCTS par coup.")
    parser.add_argument("--mcts_batch_size", type=int, default=8, help="Feuilles évaluées par appel réseau dans le MCTS.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage.")
    parser.add_argument("--max_steps", type=int, default=250, help="Coups MCTS max par partie.")
    parser.add_argument("--buffer_capacity", type=int, default=100_000, help="Capacité du replay buffer.")
    parser.add_argument("--train_steps_per_game", type=int, default=None,
                        help="Pas de gradient par partie (défaut : max(1, 2 * positions_ajoutées // batch_size)).")
    parser.add_argument("--checkpoint_every", type=int, default=10, help="Sauvegarde toutes les N parties.")
    parser.add_argument("--eval_every", type=int, default=0, help="Évaluation contre un joueur aléatoire toutes les N parties (0 = jamais).")
    parser.add_argument("--eval_games", type=int, default=4, help="Parties par évaluation.")
    parser.add_argument("--save_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin des poids (.pt).")
    parser.add_argument("--resume", action="store_true", help="Reprendre depuis le checkpoint complet (.ckpt) ou les poids (.pt).")
    parser.add_argument("--use_material_rewards", action="store_true",
                        help="Cible z = tanh(0.2 * matériel) pour les parties tronquées par --max_steps (au lieu de 0).")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile.")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    print("=== DÉMARRAGE DE L'ENTRAÎNEMENT RL (self-play MCTS) ===")
    agent = MCTSAgent(num_simulations=args.num_simulations, mcts_batch_size=args.mcts_batch_size,
                      compile_model=args.compile)
    print(f"Calculateur : {agent.device.type.upper()} | Parties : {args.num_games} | Simulations : {args.num_simulations}")

    trainer = Trainer(agent, lr=args.lr)
    start_episode = 1

    ckpt_file = checkpoint_path(args.save_path)
    if args.resume:
        if os.path.exists(ckpt_file):
            ckpt = torch.load(ckpt_file, map_location=agent.device, weights_only=True)
            agent.net.load_state_dict(clean_state_dict(ckpt["model"]))
            trainer.load_state_dict(ckpt["optimizer"])
            start_episode = int(ckpt.get("episode", 0)) + 1
            print(f"Checkpoint complet chargé depuis '{ckpt_file}' (reprise à la partie {start_episode}).")
        elif agent.load(args.save_path):
            print(f"Poids chargés depuis '{args.save_path}' (optimiseur réinitialisé).")
        else:
            print("Aucun modèle à reprendre : démarrage de zéro.")

    env = ChessEnvironment(use_material_rewards=args.use_material_rewards)
    buffer = ReplayBuffer(capacity=args.buffer_capacity)

    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"train_{datetime.now():%Y%m%d_%H%M%S}.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["episode", "moves", "result", "positions", "train_steps", "policy_loss", "value_loss", "buffer", "seconds"])
    print(f"Journal : {log_path}")

    def save_all(episode: int):
        agent.save(args.save_path)
        torch.save({"model": agent.net.state_dict(), "optimizer": trainer.state_dict(),
                    "episode": episode, "args": vars(args)}, ckpt_file)
        print(f"  --> Sauvegarde : '{args.save_path}' et '{ckpt_file}'")

    start_time = time.time()
    end_episode = start_episode + args.num_games - 1
    try:
        for episode in range(start_episode, end_episode + 1):
            game_start = time.time()
            steps, result, positions = trainer.play_self_game(env, buffer, max_steps=args.max_steps)

            n_steps = 0
            p_loss = v_loss = 0.0
            if len(buffer) >= args.batch_size:
                n_steps = args.train_steps_per_game or max(1, 2 * positions // args.batch_size)
                for _ in range(n_steps):
                    pl, vl = trainer.train_step(buffer, batch_size=args.batch_size)
                    p_loss += pl
                    v_loss += vl
                p_loss /= n_steps
                v_loss /= n_steps

            duration = time.time() - game_start
            print(f"Partie [{episode:4d}/{end_episode}] | Coups: {steps:3d} | Résultat: {result:17s} | "
                  f"Buffer: {len(buffer):6d} | Pas: {n_steps:3d} | Loss P: {p_loss:.4f} V: {v_loss:.4f} | {duration:.1f}s")
            log.writerow([episode, steps, result, positions, n_steps, f"{p_loss:.5f}", f"{v_loss:.5f}", len(buffer), f"{duration:.2f}"])
            log_file.flush()

            if episode % args.checkpoint_every == 0 or episode == end_episode:
                save_all(episode)

            if args.eval_every > 0 and episode % args.eval_every == 0:
                stats = play_match(agent, RandomAgent(), args.eval_games)
                print(f"  --> Évaluation vs aléatoire : {stats['wins']} V / {stats['draws']} N / "
                      f"{stats['losses']} D | score {stats['score']:.3f}")
    finally:
        log_file.close()

    print(f"\n=== ENTRAÎNEMENT TERMINÉ EN {time.time() - start_time:.2f} s ===")


if __name__ == "__main__":
    main()
