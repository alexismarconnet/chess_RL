import argparse
import copy
import csv
import os
import random
import sys
import time
from datetime import datetime
import numpy as np
import torch
from environment.board_encoder import decode_compact
from agent import MCTSAgent, RandomAgent
from models import ChessNet, clean_state_dict, infer_arch, save_weights
from training import ReplayBuffer, Trainer
from evaluate import play_match
from engine.parallel import ParallelRunner, SequentialRunner, default_workers, selfplay_spec
from engine.resign import ResignCalibrator
from engine.progress import Progress, format_duration

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"

LOG_COLUMNS = ["episode", "iteration", "moves", "result", "positions", "train_steps", "value_only", "policy_loss",
               "value_loss", "buffer", "seconds", "eval_random_score", "eval_reference_score", "gate_score",
               "anchor_score", "promoted", "resign_threshold", "false_resign_rate"]

# Préréglages : ils fixent des valeurs par défaut, que les options données explicitement remplacent.
PRESETS = {
    # Apprentissage depuis zéro (aucune donnée humaine) : petit réseau, beaucoup de parties.
    "scratch": dict(blocks=6, channels=64, num_simulations=100, lr=1e-3, games_per_iteration=256,
                    num_games=20_000, value_only_iterations=0, eval_opponent="both", eval_every=4),
    # Affiner le modèle supervisé par self-play (--init_from requis), avec gating.
    "finetune": dict(num_simulations=200, games_per_iteration=128, num_games=5_000, gating=True,
                     value_only_iterations=0),
    # Essai rapide d'une idée (~10-15 min) : peu de simulations, peu de parties.
    "quick": dict(num_simulations=50, games_per_iteration=64, num_games=256, gate_games=20, gate_every=1,
                  eval_games=20, eval_every=2),
}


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entraînement AlphaZero (self-play MCTS) de l'agent d'échecs.")
    parser.add_argument("--preset", type=str, choices=sorted(PRESETS), default=None,
                        help="Préréglage : scratch (depuis zéro), finetune (depuis --init_from), quick (essai rapide).")
    # Volume et rythme
    parser.add_argument("--num_games", type=int, default=20, help="Nombre total de parties de self-play.")
    parser.add_argument("--games_per_iteration", type=int, default=25,
                        help="Parties jouées avec des poids figés avant chaque phase d'entraînement.")
    parser.add_argument("--train_steps_per_iteration", type=int, default=None,
                        help="Pas de gradient par itération (défaut : max(1, 2 * positions_de_l'itération // batch_size)).")
    parser.add_argument("--value_only_iterations", type=int, default=0,
                        help="Nombre de premières itérations AVEC entraînement où seule la perte de valeur est "
                             "rétropropagée (tête policy figée ; le tronc commun apprend).")
    parser.add_argument("--batch_size", type=int, default=256, help="Taille du mini-lot d'entraînement.")
    parser.add_argument("--lr", type=float, default=None,
                        help="Taux d'apprentissage (défaut : 1e-4 avec --init_from, 1e-3 sinon).")
    parser.add_argument("--buffer_capacity", type=int, default=100_000, help="Capacité du replay buffer.")
    # Recherche et parties
    parser.add_argument("--num_simulations", type=int, default=30, help="Simulations MCTS par coup.")
    parser.add_argument("--mcts_batch_size", type=int, default=8, help="Feuilles évaluées par lot dans chaque arbre.")
    parser.add_argument("--max_steps", type=int, default=250, help="Coups MCTS max par partie.")
    parser.add_argument("--reuse_tree", action=argparse.BooleanOptionalAction, default=False,
                        help="Réutiliser le sous-arbre du coup joué au coup suivant (ses visites comptent).")
    parser.add_argument("--resign", action=argparse.BooleanOptionalAction, default=True,
                        help="Abandon calibré des parties perdues (seuil ajusté pour < 5 %% de faux abandons).")
    parser.add_argument("--resign_threshold", type=float, default=-0.9,
                        help="Seuil d'abandon le plus agressif autorisé (valeur de la racine, de -1 à 1).")
    parser.add_argument("--resign_control", type=float, default=0.1,
                        help="Fraction de parties jouées sans abandon pour mesurer les faux abandons.")
    parser.add_argument("--use_material_rewards", action="store_true",
                        help="Cible z = tanh(0.2 * matériel) pour les parties tronquées par --max_steps (au lieu de 0).")
    # Moteur
    parser.add_argument("--workers", type=int, default=None,
                        help=f"Processus CPU du moteur parallèle (défaut : {default_workers()} ; 0 = séquentiel).")
    parser.add_argument("--parallel_games", type=int, default=128, help="Parties jouées simultanément.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                        help="Inférence rapide (fp16, BatchNorm fusionnées, CUDA Graphs). --no-fp16 : fp32 exact.")
    # Réseau
    parser.add_argument("--blocks", type=int, default=8, help="Blocs résiduels (départ de zéro uniquement).")
    parser.add_argument("--channels", type=int, default=128, help="Canaux du réseau (départ de zéro uniquement).")
    # Évaluation et gating
    parser.add_argument("--eval_every", type=int, default=4, help="Évaluation toutes les N itérations (0 = jamais).")
    parser.add_argument("--eval_games", type=int, default=20, help="Parties par adversaire et par évaluation (paire).")
    parser.add_argument("--eval_opponent", type=str, choices=["random", "reference", "both"], default="reference",
                        help="Adversaire(s) d'évaluation : joueur aléatoire, modèle de référence, ou les deux.")
    parser.add_argument("--eval_reference", type=str, default=None,
                        help="Poids du modèle de référence (défaut : modèle de départ du premier lancement, conservé dans le .ckpt).")
    parser.add_argument("--eval_opening_plies", type=int, default=4,
                        help="Demi-coups aléatoires d'ouverture en évaluation, communs à chaque paire de parties.")
    parser.add_argument("--eval_simulations", type=int, default=None,
                        help="Simulations par coup pour le gating et les évaluations (défaut : --num_simulations).")
    parser.add_argument("--gating", action="store_true",
                        help="Self-play joué par le meilleur modèle validé ; le candidat le remplace s'il le bat.")
    parser.add_argument("--gate_games", type=int, default=30,
                        help="Parties candidat contre meilleur (et contre l'ancre si le seuil est atteint).")
    parser.add_argument("--gate_threshold", type=float, default=0.6, help="Score minimal pour promouvoir le candidat.")
    parser.add_argument("--gate_every", type=int, default=2, help="Gating toutes les N itérations d'entraînement.")
    # Fichiers
    parser.add_argument("--save_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin des poids (.pt).")
    parser.add_argument("--resume", action="store_true", help="Reprendre depuis le checkpoint complet (.ckpt) ou les poids (.pt).")
    parser.add_argument("--init_from", type=str, default=None,
                        help="Démarrer depuis ces poids (ex : modèle supervisé), optimiseur neuf, sans modifier ce fichier.")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile pour l'entraînement.")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.preset:
        parser.set_defaults(**PRESETS[pre.preset])
    args = parser.parse_args(argv)
    if args.init_from and args.resume:
        parser.error("--init_from et --resume sont incompatibles (choisir un seul point de départ).")
    if args.preset == "finetune" and not (args.init_from or args.resume):
        parser.error("--preset finetune demande --init_from (ex : saved_models/supervised.pt) ou --resume.")
    if args.games_per_iteration < 1:
        parser.error("--games_per_iteration doit être >= 1.")
    if args.gate_every < 1:
        parser.error("--gate_every doit être >= 1.")
    for name in ("gate_games", "eval_games"):
        if getattr(args, name) % 2:
            print(f"Attention : --{name} est impair ; la dernière ouverture ne sera jouée qu'avec une seule "
                  f"couleur (léger biais). Préférer un nombre pair.")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    # Affichage ligne par ligne même quand la sortie est redirigée (ex : `| tee`), sinon Python la garde en tampon
    sys.stdout.reconfigure(line_buffering=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    lr = resolve_lr(args.lr, args.init_from)
    eval_sims = args.eval_simulations or args.num_simulations

    print("=== DÉMARRAGE DE L'ENTRAÎNEMENT RL (self-play MCTS) ===")
    agent = MCTSAgent(model=ChessNet(num_blocks=args.blocks, hidden_dim=args.channels),
                      num_simulations=args.num_simulations, mcts_batch_size=args.mcts_batch_size,
                      compile_model=args.compile)
    start_episode = 1
    ckpt = None
    resumed_best = None
    resumed_anchor = None

    ckpt_file = checkpoint_path(args.save_path)
    best_file = best_model_path(args.save_path)
    if args.resume:
        if os.path.exists(ckpt_file):
            ckpt = torch.load(ckpt_file, map_location=agent.device, weights_only=True)
            model_sd = clean_state_dict(ckpt["model"])
            agent.set_net(ChessNet(**infer_arch(model_sd)))
            agent.net.load_state_dict(model_sd)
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

    # L'optimiseur est créé une fois l'architecture définitive connue
    trainer = Trainer(agent, lr=lr)
    if ckpt is not None:
        trainer.load_state_dict(ckpt["optimizer"])
        if args.lr is not None:  # un --lr explicite remplace celui de l'optimiseur sauvegardé
            for group in trainer.optimizer.param_groups:
                group["lr"] = lr

    print(f"Calculateur : {agent.device.type.upper()} | Réseau : {agent.net.num_blocks} blocs x "
          f"{agent.net.hidden_dim} canaux | Parties : {args.num_games} | Simulations : {args.num_simulations} | "
          f"Parties par itération : {args.games_per_iteration}")
    # lr réellement utilisé (avec --resume sans --lr, c'est celui de l'optimiseur sauvegardé)
    print(f"lr : {trainer.optimizer.param_groups[0]['lr']:g}")

    def search_agent(net, sims):
        """Agent MCTS déterministe (température 0) partageant le réseau `net`."""
        return MCTSAgent(model=net, num_simulations=sims, mcts_batch_size=args.mcts_batch_size,
                         temperature=0.0, device=agent.device)

    # Modèle de départ (ancre) : les poids du tout PREMIER lancement, conservés dans le .ckpt au fil des
    # reprises. Il sert de référence d'évaluation par défaut et de second filtre du gating.
    # Checkpoint sans ancre (ancien format) : on prend le meilleur modèle sauvegardé, sinon les poids actuels.
    start_net = copy.deepcopy(agent.net)
    if resumed_anchor is not None:
        start_net.load_state_dict(clean_state_dict(resumed_anchor))
    elif resumed_best is not None:
        start_net.load_state_dict(clean_state_dict(resumed_best))

    candidate_eval = search_agent(agent.net, eval_sims)   # le candidat, vu par les matchs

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
        best_agent = search_agent(best_net, eval_sims)
        anchor_agent = search_agent(start_net, eval_sims)
        # rl_best.pt existe dès le départ et correspond toujours au meilleur modèle de CE run
        save_weights(best_agent.net, best_file)
        print(f"Gating toutes les {args.gate_every} itération(s) : {args.gate_games} parties candidat/meilleur, "
              f"seuil {args.gate_threshold}, puis score >= 0.5 exigé contre le modèle de départ. "
              f"Meilleur modèle : '{best_file}'.")

    # Adversaires d'évaluation (le modèle évalué est le meilleur modèle avec --gating, sinon le candidat)
    evaluated = best_agent if best_agent is not None else candidate_eval
    eval_opponents = []
    if args.eval_every > 0:
        if args.eval_opponent in ("random", "both"):
            eval_opponents.append(("random", "aléatoire", RandomAgent()))
        if args.eval_opponent in ("reference", "both"):
            if args.eval_reference:
                reference = search_agent(None, eval_sims)
                if not reference.load(args.eval_reference):
                    parser.error(f"--eval_reference : fichier introuvable : {args.eval_reference}")
                ref_label = f"référence '{os.path.basename(args.eval_reference)}'"
            else:
                reference = search_agent(start_net, eval_sims)
                ref_label = "modèle de départ"
            eval_opponents.append(("reference", ref_label, reference))
        print("Évaluation {} toutes les {} itération(s) contre : {}".format(
            "de rl_best (meilleur modèle)" if best_agent is not None else "du candidat", args.eval_every,
            ", ".join(label for _, label, _ in eval_opponents)))
    eval_rng = random.Random(args.seed)
    resign_rng = random.Random(None if args.seed is None else args.seed + 1)

    calibrator = ResignCalibrator(max_threshold=args.resign_threshold)
    if ckpt is not None and "resign" in ckpt:
        calibrator.load_state_dict(ckpt["resign"])

    buffer = ReplayBuffer(capacity=args.buffer_capacity)

    if args.workers == 0:
        runner = SequentialRunner(device=agent.device, fp16=False)
        print("Moteur : séquentiel (--workers 0).")
    else:
        runner = ParallelRunner(workers=args.workers, parallel_games=args.parallel_games, seed=args.seed,
                                fp16=args.fp16, device=agent.device)
        print(f"Moteur : parallèle, {runner.n_workers} workers, {args.parallel_games} parties simultanées, "
              f"inférence {'fp16' if args.fp16 else 'fp32'} | réutilisation d'arbre : "
              f"{'oui' if args.reuse_tree else 'non'} | abandon : {'calibré' if args.resign else 'non'}")

    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"train_{datetime.now():%Y%m%d_%H%M%S}.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)
    print(f"Journal : {log_path}")

    def save_all(episode: int):
        agent.save(args.save_path)
        state = {"model": agent.net.state_dict(), "optimizer": trainer.state_dict(),
                 "episode": episode, "args": vars(args), "anchor_model": start_net.state_dict(),
                 "resign": calibrator.state_dict()}
        if best_agent is not None:
            state["best_model"] = best_agent.net.state_dict()
        elif resumed_best is not None:  # lancement sans --gating : on conserve le meilleur modèle connu
            state["best_model"] = resumed_best
        torch.save(state, ckpt_file)
        print(f"  --> Sauvegarde : '{args.save_path}' et '{ckpt_file}'")

    def match(a, b, n_games, label):
        with Progress(label, n_games) as bar:
            return play_match(a, b, n_games, opening_plies=args.eval_opening_plies, rng=eval_rng,
                              runner=runner, reuse_tree=args.reuse_tree, progress=bar)

    start_time = time.time()
    end_episode = start_episode + args.num_games - 1
    episode = start_episode
    local_iteration = 0
    trained_iterations = 0  # itérations de ce lancement ayant réellement fait des pas de gradient
    promotions = 0
    # rl_best encore identique au modèle de départ (aucune promotion depuis le premier lancement)
    best_is_anchor = best_agent is not None and not args.eval_reference and all(
        torch.equal(a, b) for a, b in zip(best_agent.net.state_dict().values(), start_net.state_dict().values()))
    selfplay_net = best_agent.net if best_agent is not None else agent.net
    selfplay_cfg = agent.search_config()
    try:
        while episode <= end_episode:
            local_iteration += 1
            iteration = (episode - 1) // args.games_per_iteration + 1
            n_games = min(args.games_per_iteration, end_episode - episode + 1)

            # 1. Self-play avec des poids figés (toutes les parties de l'itération en parallèle)
            threshold = calibrator.threshold() if args.resign else None
            specs, controls = [], []
            for _ in range(n_games):
                resign = None
                if args.resign:
                    control = threshold is None or resign_rng.random() < args.resign_control
                    resign = {"threshold": threshold, "consecutive": 3, "control": control}
                    controls.append(control)
                specs.append(selfplay_spec("selfplay", selfplay_cfg, max_steps=args.max_steps,
                                           use_material=args.use_material_rewards, reuse_tree=args.reuse_tree,
                                           resign=resign))
            done_before = episode - start_episode            # parties déjà jouées dans ce lancement
            run_rate = done_before / (time.time() - start_time) if done_before else None   # tout compris

            def run_status(done, first=episode - 1, rate=run_rate):
                text = f"run {first + done}/{end_episode}"
                if rate and end_episode - first - done > 0:
                    text += f" | fin du run ~{format_duration((end_episode - first - done) / rate)}"
                return text

            phase_start = time.time()
            with Progress(f"Self-play it. {iteration}", n_games, extra=run_status) as bar:
                records = runner.run(specs, {"selfplay": selfplay_net}, progress=bar)
            phase_time = time.time() - phase_start

            rows = []
            positions_it = 0
            for g, rec in enumerate(records):
                if args.resign and controls[g]:
                    calibrator.add(rec["resign_w"], rec["winner"])
                for compact, (idx, probs), z in rec["positions"]:
                    buffer.push_sparse(decode_compact(compact), idx, probs, z)
                positions_it += len(rec["positions"])
                rows.append({"episode": episode, "iteration": iteration, "moves": rec["steps"],
                             "result": rec["result"], "positions": len(rec["positions"]), "train_steps": 0,
                             "buffer": len(buffer), "seconds": f"{phase_time / n_games:.2f}"})
                episode += 1
            results = [r["result"] for r in records]
            n_resigned = sum(r["resigned"] for r in records)
            print(f"Itération {iteration} | {n_games} parties en {phase_time:.0f} s "
                  f"({3600 * n_games / max(phase_time, 1e-9):.0f} parties/h) | "
                  f"Blancs {sum(r.startswith('white_win') for r in results)} / "
                  f"Noirs {sum(r.startswith('black_win') for r in results)} / "
                  f"nulles {sum(not r.startswith(('white_win', 'black_win')) for r in results)} "
                  f"(dont {n_resigned} abandons) | {positions_it} positions | buffer {len(buffer)} | "
                  f"parties {episode - 1}/{end_episode}")
            last = rows[-1]
            if args.resign:
                fp_rate, _ = calibrator.false_positive_rate(threshold) if threshold is not None else (None, 0)
                last["resign_threshold"] = "" if threshold is None else f"{threshold:.2f}"
                last["false_resign_rate"] = "" if fp_rate is None else f"{fp_rate:.3f}"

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
            last["train_steps"] = n_steps
            if n_steps:
                last.update({"value_only": int(value_only), "policy_loss": f"{p_loss:.5f}",
                             "value_loss": f"{v_loss:.5f}"})
                print(f"== Itération {iteration} : {n_steps} pas de gradient{' (valeur seule)' if value_only else ''} "
                      f"| Loss P: {p_loss:.4f} V: {v_loss:.4f}")
            else:
                print(f"== Itération {iteration} : buffer trop petit ({len(buffer)} < {args.batch_size}), pas d'entraînement")

            # 3. Gating (toutes les --gate_every itérations d'entraînement)
            if best_agent is not None and n_steps > 0 and trained_iterations % args.gate_every == 0:
                stats = match(candidate_eval, best_agent, args.gate_games, "Gating")
                promoted = gate_passes(stats["score"], args.gate_threshold)
                last["gate_score"] = f"{stats['score']:.3f}"
                print(f"  --> Gating candidat vs meilleur : {stats['wins']} V / {stats['draws']} N / {stats['losses']} D | "
                      f"score {stats['score']:.3f} (seuil {args.gate_threshold})")
                if promoted:
                    # Contrôle contre l'ancre (joué seulement si le seuil est atteint, donc rarement)
                    anchor = match(candidate_eval, anchor_agent, args.gate_games, "Contrôle vs départ")
                    last["anchor_score"] = f"{anchor['score']:.3f}"
                    promoted = anchor_passes(anchor["score"])
                    print(f"  --> Contrôle vs modèle de départ : {anchor['wins']} V / {anchor['draws']} N / "
                          f"{anchor['losses']} D | score {anchor['score']:.3f} (minimum 0.5)")
                last["promoted"] = int(promoted)
                if promoted:
                    best_agent.net.load_state_dict(agent.net.state_dict())
                    best_is_anchor = False
                    save_weights(best_agent.net, best_file)
                    promotions += 1
                print(f"  --> {'PROMU : nouveau meilleur modèle' if promoted else 'Non promu'}")

            # 4. Évaluation
            if eval_opponents and local_iteration % args.eval_every == 0:
                for key, label, opponent in eval_opponents:
                    if key == "reference" and best_is_anchor:
                        # Match d'un modèle contre lui-même : score 0.5 garanti, inutile de le jouer
                        print(f"  --> Évaluation vs {label} : ignorée (aucune promotion, rl_best = modèle de départ)")
                        continue
                    stats = match(evaluated, opponent, args.eval_games, f"Évaluation vs {label}")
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
        runner.close()

    if best_agent is not None:
        if promotions:
            print(f"\n{promotions} promotion(s) : meilleur modèle dans '{best_file}'.")
        else:
            print(f"\nAucune promotion pendant ce lancement : '{best_file}' contient toujours le meilleur modèle "
                  f"au démarrage du lancement.")
    print(f"\n=== ENTRAÎNEMENT TERMINÉ EN {time.time() - start_time:.2f} s ===")


if __name__ == "__main__":
    main()
