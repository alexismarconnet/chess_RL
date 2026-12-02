import argparse
import copy
import csv
import os
import random
import time
from datetime import datetime
import numpy as np
import torch
from environment import ChessEnvironment
from agent import MCTSAgent, RandomAgent
from models import clean_state_dict, save_weights
from training import ReplayBuffer, Trainer
from evaluate import play_match

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"

LOG_COLUMNS = ["episode", "iteration", "moves", "result", "positions", "train_steps", "value_only", "policy_loss",
               "value_loss", "buffer", "seconds", "eval_random_score", "eval_reference_score", "gate_score",
               "anchor_score", "promoted"]


def checkpoint_path(save_path: str) -> str:
    """Chemin du checkpoint complet (poids + optimiseur + compteur) associé à `save_path`."""
    return os.path.splitext(save_path)[0] + ".ckpt"


def best_model_path(save_path: str) -> str:
    """Chemin des poids du meilleur modèle validé par le gating."""
    return os.path.splitext(save_path)[0] + "_best.pt"


def gate_passes(score: float, threshold: float) -> bool:
    """Le candidat remplace le meilleur modèle si son score contre lui atteint le seuil."""
    return score >= threshold


def anchor_passes(score: float) -> bool:
    """Second filtre : le candidat ne doit pas faire moins bien que le modèle de départ (ancre)."""
    return score >= 0.5


def resolve_lr(lr, init_from) -> float:
    """lr explicite prioritaire ; sinon 1e-4 pour affiner un modèle existant, 1e-3 depuis zéro."""
    if lr is not None:
        return lr
    return 1e-4 if init_from else 1e-3


def main():
    parser = argparse.ArgumentParser(description="Entraînement AlphaZero (self-play MCTS) de l'agent d'échecs.")
    parser.add_argument("--num_games", type=int, default=20, help="Nombre total de parties de self-play.")
    parser.add_argument("--games_per_iteration", type=int, default=25,
                        help="Parties jouées avec des poids figés avant chaque phase d'entraînement.")
    parser.add_argument("--train_steps_per_iteration", type=int, default=None,
                        help="Pas de gradient par itération (défaut : max(1, 2 * positions_de_l'itération // batch_size)).")
    parser.add_argument("--value_only_iterations", type=int, default=0,
                        help="Nombre de premières itérations AVEC entraînement où seule la perte de valeur est "
                             "rétropropagée (tête policy figée ; le tronc commun apprend).")
    parser.add_argument("--batch_size", type=int, default=256, help="Taille du mini-lot d'entraînement.")
    parser.add_argument("--num_simulations", type=int, default=30, help="Simulations MCTS par coup.")
    parser.add_argument("--mcts_batch_size", type=int, default=8, help="Feuilles évaluées par appel réseau dans le MCTS.")
    parser.add_argument("--lr", type=float, default=None,
                        help="Taux d'apprentissage (défaut : 1e-4 avec --init_from, 1e-3 sinon).")
    parser.add_argument("--max_steps", type=int, default=250, help="Coups MCTS max par partie.")
    parser.add_argument("--buffer_capacity", type=int, default=100_000, help="Capacité du replay buffer.")
    parser.add_argument("--eval_every", type=int, default=1, help="Évaluation toutes les N itérations (0 = jamais).")
    parser.add_argument("--eval_games", type=int, default=10, help="Parties par adversaire et par évaluation (de préférence paire).")
    parser.add_argument("--eval_opponent", type=str, choices=["random", "reference", "both"], default="both",
                        help="Adversaire(s) d'évaluation : joueur aléatoire, modèle de référence, ou les deux.")
    parser.add_argument("--eval_reference", type=str, default=None,
                        help="Poids du modèle de référence (défaut : modèle de départ du premier lancement, conservé dans le .ckpt).")
    parser.add_argument("--eval_opening_plies", type=int, default=4,
                        help="Demi-coups aléatoires d'ouverture en évaluation, communs à chaque paire de parties.")
    parser.add_argument("--gating", action="store_true",
                        help="Self-play joué par le meilleur modèle validé ; le candidat le remplace s'il le bat.")
    parser.add_argument("--gate_games", type=int, default=30,
                        help="Parties candidat contre meilleur à chaque itération (et contre l'ancre si le seuil est atteint).")
    parser.add_argument("--gate_threshold", type=float, default=0.6, help="Score minimal pour promouvoir le candidat.")
    parser.add_argument("--save_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin des poids (.pt).")
    parser.add_argument("--resume", action="store_true", help="Reprendre depuis le checkpoint complet (.ckpt) ou les poids (.pt).")
    parser.add_argument("--init_from", type=str, default=None,
                        help="Démarrer depuis ces poids (ex : modèle supervisé), optimiseur neuf, sans modifier ce fichier.")
    parser.add_argument("--use_material_rewards", action="store_true",
                        help="Cible z = tanh(0.2 * matériel) pour les parties tronquées par --max_steps (au lieu de 0).")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile.")
    args = parser.parse_args()

    if args.init_from and args.resume:
        parser.error("--init_from et --resume sont incompatibles (choisir un seul point de départ).")
    if args.games_per_iteration < 1:
        parser.error("--games_per_iteration doit être >= 1.")
    for name in ("gate_games", "eval_games"):
        if getattr(args, name) % 2:
            print(f"Attention : --{name} est impair ; la dernière ouverture ne sera jouée qu'avec une seule "
                  f"couleur (léger biais). Préférer un nombre pair.")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    lr = resolve_lr(args.lr, args.init_from)

    print("=== DÉMARRAGE DE L'ENTRAÎNEMENT RL (self-play MCTS) ===")
    agent = MCTSAgent(num_simulations=args.num_simulations, mcts_batch_size=args.mcts_batch_size,
                      compile_model=args.compile)
    print(f"Calculateur : {agent.device.type.upper()} | Parties : {args.num_games} | Simulations : {args.num_simulations} | "
          f"Parties par itération : {args.games_per_iteration}")

    trainer = Trainer(agent, lr=lr)
    start_episode = 1
    resumed_best = None
    resumed_anchor = None

    ckpt_file = checkpoint_path(args.save_path)
    best_file = best_model_path(args.save_path)
    if args.resume:
        if os.path.exists(ckpt_file):
            ckpt = torch.load(ckpt_file, map_location=agent.device, weights_only=True)
            agent.net.load_state_dict(clean_state_dict(ckpt["model"]))
            trainer.load_state_dict(ckpt["optimizer"])
            if args.lr is not None:  # un --lr explicite remplace celui de l'optimiseur sauvegardé
                for group in trainer.optimizer.param_groups:
                    group["lr"] = lr
            start_episode = int(ckpt.get("episode", 0)) + 1
            resumed_best = ckpt.get("best_model")
            resumed_anchor = ckpt.get("anchor_model")
            print(f"Checkpoint complet chargé depuis '{ckpt_file}' (reprise à la partie {start_episode}).")
        elif agent.load(args.save_path):
            print(f"Poids chargés depuis '{args.save_path}' (optimiseur réinitialisé).")
        else:
            print("Aucun modèle à reprendre : démarrage de zéro.")
    elif args.init_from:
        if not agent.load(args.init_from):
            parser.error(f"--init_from : fichier introuvable : {args.init_from}")
        print(f"Poids initiaux chargés depuis '{args.init_from}' (optimiseur neuf).")
        if os.path.abspath(args.init_from) == os.path.abspath(args.save_path):
            print("  Attention : --save_path est identique à --init_from, le modèle de départ sera écrasé.")

    # lr réellement utilisé (avec --resume sans --lr, c'est celui de l'optimiseur sauvegardé)
    print(f"lr : {trainer.optimizer.param_groups[0]['lr']:g}")

    def search_agent(net):
        """Agent MCTS déterministe (température 0) utilisé pour le self-play du meilleur modèle et les matchs."""
        return MCTSAgent(model=net, num_simulations=args.num_simulations, mcts_batch_size=args.mcts_batch_size,
                         temperature=0.0, device=agent.device)

    # Modèle de départ (ancre) : les poids du tout PREMIER lancement, conservés dans le .ckpt au fil des
    # reprises. Il sert de référence d'évaluation par défaut et de second filtre du gating.
    # Checkpoint sans ancre (ancien format) : on prend le meilleur modèle sauvegardé, sinon les poids actuels.
    start_net = copy.deepcopy(agent.net)
    if resumed_anchor is not None:
        start_net.load_state_dict(clean_state_dict(resumed_anchor))
    elif resumed_best is not None:
        start_net.load_state_dict(clean_state_dict(resumed_best))

    # Gating : le meilleur modèle validé joue le self-play. Un candidat n'est promu que s'il bat ce meilleur
    # modèle ET fait au moins jeu égal avec l'ancre, ce qui empêche les promotions « chanceuses »
    # successives de dériver vers un modèle moins bon que le départ.
    best_agent = None
    anchor_agent = None
    if args.gating:
        best_net = copy.deepcopy(agent.net)
        if resumed_best is not None:
            best_net.load_state_dict(clean_state_dict(resumed_best))
            print("Meilleur modèle repris depuis le checkpoint.")
        best_agent = search_agent(best_net)
        trainer.selfplay_agent = best_agent
        anchor_agent = search_agent(start_net)

        # rl_best.pt existe dès le départ et correspond toujours au meilleur modèle de CE run
        # (sinon un fichier d'un run précédent pourrait rester en place).
        save_weights(best_agent.net, best_file)
        print(f"Gating : {args.gate_games} parties candidat/meilleur par itération, seuil {args.gate_threshold}, "
              f"puis score >= 0.5 exigé contre le modèle de départ. Meilleur modèle : '{best_file}'.")

    # Adversaires d'évaluation
    eval_opponents = []
    if args.eval_every > 0:
        if args.eval_opponent in ("random", "both"):
            eval_opponents.append(("random", "aléatoire", RandomAgent()))
        if args.eval_opponent in ("reference", "both"):
            if args.eval_reference:
                reference = search_agent(None)
                if not reference.load(args.eval_reference):
                    parser.error(f"--eval_reference : fichier introuvable : {args.eval_reference}")
                ref_label = f"référence '{os.path.basename(args.eval_reference)}'"
            else:
                reference = search_agent(start_net)
                ref_label = "modèle de départ"
            eval_opponents.append(("reference", ref_label, reference))
        print("Évaluation toutes les {} itération(s) contre : {}".format(
            args.eval_every, ", ".join(label for _, label, _ in eval_opponents)))
    eval_rng = random.Random(args.seed)

    env = ChessEnvironment(use_material_rewards=args.use_material_rewards)
    buffer = ReplayBuffer(capacity=args.buffer_capacity)

    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"train_{datetime.now():%Y%m%d_%H%M%S}.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)
    print(f"Journal : {log_path}")

    def save_all(episode: int):
        agent.save(args.save_path)
        ckpt = {"model": agent.net.state_dict(), "optimizer": trainer.state_dict(),
                "episode": episode, "args": vars(args)}
        ckpt["anchor_model"] = start_net.state_dict()
        if best_agent is not None:
            ckpt["best_model"] = best_agent.net.state_dict()
        elif resumed_best is not None:  # lancement sans --gating : on conserve le meilleur modèle connu
            ckpt["best_model"] = resumed_best
        torch.save(ckpt, ckpt_file)
        print(f"  --> Sauvegarde : '{args.save_path}' et '{ckpt_file}'")

    start_time = time.time()
    end_episode = start_episode + args.num_games - 1
    episode = start_episode
    local_iteration = 0
    trained_iterations = 0  # itérations de ce lancement ayant réellement fait des pas de gradient
    promotions = 0
    try:
        while episode <= end_episode:
            local_iteration += 1
            iteration = (episode - 1) // args.games_per_iteration + 1
            n_games = min(args.games_per_iteration, end_episode - episode + 1)

            # 1. Self-play avec des poids figés
            rows = []
            positions_it = 0
            for _ in range(n_games):
                game_start = time.time()
                steps, result, positions = trainer.play_self_game(env, buffer, max_steps=args.max_steps)
                duration = time.time() - game_start
                positions_it += positions
                print(f"Partie [{episode:4d}/{end_episode}] | It. {iteration:3d} | Coups: {steps:3d} | "
                      f"Résultat: {result:17s} | Buffer: {len(buffer):6d} | {duration:.1f}s")
                rows.append({"episode": episode, "iteration": iteration, "moves": steps, "result": result,
                             "positions": positions, "train_steps": 0, "buffer": len(buffer),
                             "seconds": f"{duration:.2f}"})
                episode += 1

            # 2. Entraînement sur le buffer
            # La phase « valeur seule » se compte en itérations qui entraînent vraiment :
            # une itération sans pas de gradient (buffer trop petit) ne la consomme pas.
            value_only = trained_iterations < args.value_only_iterations
            n_steps = 0
            p_loss = v_loss = 0.0
            if len(buffer) >= args.batch_size:
                trained_iterations += 1
                if not value_only and args.value_only_iterations > 0 \
                        and trained_iterations == args.value_only_iterations + 1:
                    # Fin de la phase « valeur seule » : état AdamW neuf pour la tête policy
                    trainer.reset_policy_head_optimizer_state()
                    print("  (fin de la phase valeur seule : état de l'optimiseur de la tête policy réinitialisé)")
                n_steps = args.train_steps_per_iteration or max(1, 2 * positions_it // args.batch_size)
                for _ in range(n_steps):
                    pl, vl = trainer.train_step(buffer, batch_size=args.batch_size,
                                                policy_weight=0.0 if value_only else 1.0)
                    p_loss += pl
                    v_loss += vl
                p_loss /= n_steps
                v_loss /= n_steps
            last = rows[-1]
            last["train_steps"] = n_steps
            if n_steps:
                last.update({"value_only": int(value_only), "policy_loss": f"{p_loss:.5f}",
                             "value_loss": f"{v_loss:.5f}"})
                print(f"== Itération {iteration} : {n_steps} pas de gradient{' (valeur seule)' if value_only else ''} "
                      f"| Loss P: {p_loss:.4f} V: {v_loss:.4f}")
            else:
                print(f"== Itération {iteration} : buffer trop petit ({len(buffer)} < {args.batch_size}), pas d'entraînement")

            # 3. Gating : le candidat remplace-t-il le meilleur modèle ?
            if best_agent is not None and n_steps > 0:
                stats = play_match(agent, best_agent, args.gate_games,
                                   opening_plies=args.eval_opening_plies, rng=eval_rng)
                promoted = gate_passes(stats["score"], args.gate_threshold)
                last["gate_score"] = f"{stats['score']:.3f}"
                print(f"  --> Gating candidat vs meilleur : {stats['wins']} V / {stats['draws']} N / {stats['losses']} D | "
                      f"score {stats['score']:.3f} (seuil {args.gate_threshold})")
                if promoted:
                    # Contrôle contre l'ancre (joué seulement si le seuil est atteint, donc rarement)
                    anchor = play_match(agent, anchor_agent, args.gate_games,
                                        opening_plies=args.eval_opening_plies, rng=eval_rng)
                    last["anchor_score"] = f"{anchor['score']:.3f}"
                    promoted = anchor_passes(anchor["score"])
                    print(f"  --> Contrôle vs modèle de départ : {anchor['wins']} V / {anchor['draws']} N / "
                          f"{anchor['losses']} D | score {anchor['score']:.3f} (minimum 0.5)")
                last["promoted"] = int(promoted)
                if promoted:
                    best_agent.net.load_state_dict(agent.net.state_dict())
                    save_weights(best_agent.net, best_file)
                    promotions += 1
                print(f"  --> {'PROMU : nouveau meilleur modèle' if promoted else 'Non promu'}")

            # 4. Évaluation
            if eval_opponents and local_iteration % args.eval_every == 0:
                for key, label, opponent in eval_opponents:
                    stats = play_match(agent, opponent, args.eval_games,
                                       opening_plies=args.eval_opening_plies, rng=eval_rng)
                    last[f"eval_{key}_score"] = f"{stats['score']:.3f}"
                    verdict = " (0.5 = égalité ; > 0.5 = meilleur que la référence)" if key == "reference" else ""
                    print(f"  --> Évaluation vs {label} : {stats['wins']} V / {stats['draws']} N / "
                          f"{stats['losses']} D | score {stats['score']:.3f}{verdict}")

            # 5. Sauvegarde et journal
            save_all(episode - 1)
            for row in rows:
                log.writerow([row.get(col, "") for col in LOG_COLUMNS])
            log_file.flush()
    finally:
        log_file.close()

    if best_agent is not None:
        if promotions:
            print(f"\n{promotions} promotion(s) : meilleur modèle dans '{best_file}'.")
        else:
            print(f"\nAucune promotion pendant ce lancement : '{best_file}' contient toujours le meilleur modèle "
                  f"au démarrage du lancement.")
    print(f"\n=== ENTRAÎNEMENT TERMINÉ EN {time.time() - start_time:.2f} s ===")


if __name__ == "__main__":
    main()
