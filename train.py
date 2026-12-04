import argparse
import copy
import csv
import math
import os
import random
import sys
import time
from datetime import datetime
import numpy as np
import torch
from agent import MCTSAgent, RandomAgent
from models import ChessNet, clean_state_dict, infer_arch, save_weights
from training import ReplayBuffer, Trainer
from evaluate import play_match
from engine.parallel import ParallelRunner, SequentialRunner, default_workers, selfplay_spec
from engine.resign import ResignCalibrator
from engine.progress import Progress, format_duration
from engine.stats import elo_with_margin, format_elo, sprt_decision, sprt_llr
from training.run_metrics import RunRecorder, read_events

DEFAULT_MODEL_PATH = "saved_models/chess_agent.pt"
ELITE_POSITIONS = 50_000     # étalon Elite : positions de validation fixes
FRESH_POSITIONS = 20_000     # positions neuves mesurées par itération (au plus)

LOG_COLUMNS = ["episode", "iteration", "moves", "result", "positions", "train_steps", "value_only", "policy_loss",
               "value_loss", "buffer", "seconds", "lr", "eval_random_score", "eval_reference_score", "gate_score",
               "gate_games", "gate_llr", "promoted", "resign_threshold", "false_resign_rate"]

# Préréglages : ils fixent des valeurs par défaut, que les options données explicitement remplacent.
PRESETS = {
    # Apprentissage depuis zéro (aucune donnée humaine) : petit réseau, beaucoup de parties.
    "scratch": dict(blocks=6, channels=64, num_simulations=100, lr=1e-3, games_per_iteration=256,
                    num_games=20_000, value_only_iterations=0, eval_opponent="both", eval_every=4),
    # Affiner le modèle supervisé par self-play (--init_from requis), avec gating.
    "finetune": dict(num_simulations=200, games_per_iteration=128, num_games=5_000, gating=True,
                     value_only_iterations=0),
    # Essai rapide d'une idée (~10-15 min) : peu de simulations, peu de parties.
    "quick": dict(num_simulations=50, games_per_iteration=64, num_games=256, gate_batch=16, gate_max_games=64,
                  gate_every=1, eval_games=20, eval_every=2),
}


def checkpoint_path(save_path: str) -> str:
    """Chemin du checkpoint complet (poids + optimiseur + compteur) associé à `save_path`."""
    return os.path.splitext(save_path)[0] + ".ckpt"


def best_model_path(save_path: str) -> str:
    """Chemin des poids du meilleur modèle validé par le gating."""
    return os.path.splitext(save_path)[0] + "_best.pt"


def report_dir_for(args) -> str:
    """Dossier du rapport de la run : <report_dir>/<nom du fichier de --save_path sans extension>."""
    return os.path.join(args.report_dir, os.path.splitext(os.path.basename(args.save_path))[0])


def prepare_report_dir(args) -> str:
    """
    Au départ de zéro (sans --resume), un rapport existant du même nom est renommé <nom>_<date> (rien n'est
    perdu ; les poids, eux, sont écrasés comme avant). Avec --resume, l'historique continue dans le même dossier.
    """
    report_dir = report_dir_for(args)
    if not args.resume and os.path.exists(os.path.join(report_dir, "metrics.jsonl")):
        archived = f"{report_dir}_{datetime.now():%Y%m%d_%H%M%S}"
        os.rename(report_dir, archived)
        print(f"Rapport précédent du même nom déplacé dans '{archived}'.")
    return report_dir


def elite_yardstick(net, elite, device) -> dict:
    """Étalon Elite : policy / value sur des positions de parties humaines fixes, et symétrie Blancs/Noirs."""
    from training.evaluation import evaluate_positions, symmetry
    compact, action, z, legal, sym = elite
    amp = device.type == "cuda"
    res = evaluate_positions(net, compact, action, z, legal, device, amp=amp)
    res["symmetry"] = symmetry(net, sym, device, amp=amp)["value_gap_mean"]
    return res


def lr_at(base_lr: float, progress: float, decay: bool, min_ratio: float) -> float:
    """lr de l'itération : décroissance cosinus de base_lr à min_ratio * base_lr sur le run (progress de 0 à 1)."""
    if not decay:
        return base_lr
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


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
    parser.add_argument("--num_games", type=int, default=20,
                        help="Nombre TOTAL de parties de self-play du run, reprises comprises : avec --resume, le "
                             "run continue jusqu'à ce total (la décroissance du lr s'étale sur ce total).")
    parser.add_argument("--games_per_iteration", type=int, default=25,
                        help="Parties jouées avec des poids figés avant chaque phase d'entraînement.")
    parser.add_argument("--train_steps_per_iteration", type=int, default=None,
                        help="Pas de gradient par itération (défaut : max(1, 2 * positions_de_l'itération // batch_size)).")
    parser.add_argument("--value_only_iterations", type=int, default=0,
                        help="Nombre de premières itérations AVEC entraînement où seule la perte de valeur est "
                             "rétropropagée (tête policy figée ; le tronc commun apprend).")
    parser.add_argument("--batch_size", type=int, default=256, help="Taille du mini-lot d'entraînement.")
    parser.add_argument("--lr", type=float, default=None,
                        help="Taux d'apprentissage de départ (défaut : 1e-4 avec --init_from, 1e-3 sinon).")
    parser.add_argument("--lr_decay", action=argparse.BooleanOptionalAction, default=True,
                        help="Décroissance cosinus du lr sur les parties du lancement, jusqu'à --lr_min_ratio x lr.")
    parser.add_argument("--lr_min_ratio", type=float, default=0.1, help="lr final / lr de départ (avec --lr_decay).")
    parser.add_argument("--buffer_capacity", type=int, default=100_000, help="Capacité du replay buffer.")
    # Recherche et parties
    parser.add_argument("--num_simulations", type=int, default=30,
                        help="Simulations MCTS des recherches complètes (celles qui servent de cibles).")
    parser.add_argument("--full_search_fraction", type=float, default=0.25,
                        help="Part des coups de self-play joués avec une recherche complète et enregistrés comme "
                             "positions d'entraînement ; les autres coups utilisent une recherche rapide (KataGo). "
                             "1 : tous les coups sont complets.")
    parser.add_argument("--fast_simulations", type=int, default=None,
                        help="Simulations des recherches rapides (défaut : num_simulations / 4).")
    parser.add_argument("--prune_policy", action=argparse.BooleanOptionalAction, default=True,
                        help="Retirer des cibles pi les visites dues seulement à l'exploration (KataGo).")
    parser.add_argument("--mcts_batch_size", type=int, default=8, help="Feuilles évaluées par lot dans chaque arbre.")
    parser.add_argument("--max_steps", type=int, default=400, help="Demi-coups joués par MCTS max par partie, ouverture aléatoire non comprise (au-delà : z = 0).")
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
    parser.add_argument("--eval_games", type=int, default=64, help="Parties par adversaire et par évaluation (paire).")
    parser.add_argument("--eval_opponent", type=str, choices=["random", "reference", "both"], default="reference",
                        help="Adversaire(s) d'évaluation : joueur aléatoire, modèle de référence, ou les deux.")
    parser.add_argument("--eval_reference", type=str, default=None,
                        help="Poids du modèle de référence (défaut : modèle de départ du premier lancement, conservé dans le .ckpt).")
    parser.add_argument("--eval_opening_plies", type=int, default=4,
                        help="Demi-coups aléatoires d'ouverture (nombre pair) en évaluation, communs à chaque paire.")
    parser.add_argument("--eval_simulations", type=int, default=None,
                        help="Simulations par coup pour le gating et les évaluations (défaut : --num_simulations).")
    parser.add_argument("--gating", action="store_true",
                        help="Self-play joué par le meilleur modèle validé ; le candidat le remplace s'il le bat (SPRT).")
    parser.add_argument("--gate_every", type=int, default=2, help="Gating toutes les N itérations d'entraînement.")
    parser.add_argument("--gate_elo0", type=float, default=0.0, help="SPRT : écart d'Elo de l'hypothèse H0 (pas mieux).")
    parser.add_argument("--gate_elo1", type=float, default=25.0, help="SPRT : écart d'Elo de l'hypothèse H1 (mieux).")
    parser.add_argument("--gate_alpha", type=float, default=0.1, help="SPRT : risque de promouvoir à tort.")
    parser.add_argument("--gate_beta", type=float, default=0.1, help="SPRT : risque de rejeter un vrai progrès.")
    parser.add_argument("--gate_batch", type=int, default=32, help="SPRT : parties par lot (nombre pair).")
    parser.add_argument("--gate_max_games", type=int, default=256,
                        help="SPRT : parties max ; sans conclusion, le candidat n'est pas promu.")
    # Fichiers
    parser.add_argument("--save_path", type=str, default=DEFAULT_MODEL_PATH, help="Chemin des poids (.pt).")
    parser.add_argument("--resume", action="store_true",
                        help="Reprendre depuis le checkpoint complet (.ckpt) ou les poids (.pt) de --save_path "
                             "(erreur si aucun des deux n'existe).")
    parser.add_argument("--init_from", type=str, default=None,
                        help="Démarrer depuis ces poids (ex : modèle supervisé), optimiseur neuf, sans modifier ce fichier.")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire.")
    parser.add_argument("--compile", action="store_true", help="Utiliser torch.compile pour l'entraînement.")
    # Rapport de fin d'entraînement
    parser.add_argument("--report_dir", type=str, default="reports",
                        help="Dossier parent des rapports : <report_dir>/<nom de --save_path>/report.md.")
    parser.add_argument("--val_data", type=str, default=None,
                        help="Shards supervisés (ex : data/shards/elite_v2) : étalon Elite mesuré à chaque évaluation "
                             f"({ELITE_POSITIONS} positions de validation fixes).")
    parser.add_argument("--strength_eval", action=argparse.BooleanOptionalAction, default=True,
                        help="En fin de run : Elo contre Stockfish du modèle de départ puis de rl_best (environ 2 h).")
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
    for name in ("gate_batch", "eval_games"):
        if getattr(args, name) % 2:
            print(f"Attention : --{name} est impair ; la dernière ouverture ne sera jouée qu'avec une seule "
                  f"couleur (léger biais). Préférer un nombre pair.")
    if args.eval_opening_plies % 2:
        parser.error("--eval_opening_plies doit être pair (chaque camp joue autant de coups aléatoires).")
    if not 0 < args.full_search_fraction <= 1:
        parser.error("--full_search_fraction doit être dans ]0, 1].")
    if args.fast_simulations is None:
        args.fast_simulations = max(1, args.num_simulations // 4)
    if args.val_data:
        from training.shards import shard_paths
        if not all(os.path.exists(p) for p in shard_paths(args.val_data, "val").values()):
            parser.error(f"--val_data : pas de shard de validation (val.*.npy) dans '{args.val_data}'.")
    if args.resume and not (os.path.exists(checkpoint_path(args.save_path)) or os.path.exists(args.save_path)):
        parser.error(f"--resume : rien à reprendre, ni '{checkpoint_path(args.save_path)}' ni '{args.save_path}' "
                     f"n'existe (vérifiez --save_path ; pour partir d'un modèle, utilisez --init_from).")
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
    run_init_from = args.init_from   # poids de départ du PREMIER lancement (None : réseau neuf), gardé dans le .ckpt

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
            run_init_from = ckpt.get("init_from")
            print(f"Checkpoint complet chargé depuis '{ckpt_file}' (reprise à la partie {start_episode}).")
            if start_episode > args.num_games:
                parser.error(f"--resume : le run est déjà allé jusqu'à la partie {start_episode - 1}, et --num_games "
                             f"({args.num_games}) est le nombre TOTAL de parties du run. Pour le prolonger, donnez un "
                             f"--num_games plus grand (la décroissance du lr s'étire alors jusqu'au nouveau total).")
        else:   # parse_args a vérifié qu'au moins le .pt existe
            agent.load(args.save_path)
            print(f"Poids chargés depuis '{args.save_path}' (optimiseur et buffer réinitialisés).")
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
        if args.lr is None:   # sans --lr explicite, on garde le lr de départ du premier lancement
            lr = float(ckpt.get("base_lr", trainer.optimizer.param_groups[0]["lr"]))

    print(f"Calculateur : {agent.device.type.upper()} | Réseau : {agent.net.num_blocks} blocs x "
          f"{agent.net.hidden_dim} canaux | Parties : {args.num_games} au total | Parties par itération : "
          f"{args.games_per_iteration}")
    print(f"Recherche : {args.num_simulations} simulations (coups enregistrés, {args.full_search_fraction:.0%} des "
          f"coups{', cibles élaguées' if args.prune_policy else ''}), {args.fast_simulations} pour les autres")
    print(f"lr de départ : {lr:g}" + (f", décroissance cosinus jusqu'à {lr * args.lr_min_ratio:g} en fin de run"
                                       if args.lr_decay else " (constant)"))

    def search_agent(net, sims):
        """Agent MCTS déterministe (température 0) partageant le réseau `net`."""
        return MCTSAgent(model=net, num_simulations=sims, mcts_batch_size=args.mcts_batch_size,
                         temperature=0.0, device=agent.device)

    # Modèle de départ (ancre) : les poids du tout PREMIER lancement, conservés dans le .ckpt au fil des
    # reprises. Il sert de référence d'évaluation par défaut (progrès du run par rapport au départ).
    # Checkpoint sans ancre (ancien format) : on prend le meilleur modèle sauvegardé, sinon les poids actuels.
    start_net = copy.deepcopy(agent.net)
    if resumed_anchor is not None:
        start_net.load_state_dict(clean_state_dict(resumed_anchor))
    elif resumed_best is not None:
        start_net.load_state_dict(clean_state_dict(resumed_best))

    candidate_eval = search_agent(agent.net, eval_sims)   # le candidat, vu par les matchs

    # Gating : le meilleur modèle validé joue le self-play. Un candidat n'est promu que si un test séquentiel
    # (SPRT) conclut qu'il est meilleur ; le risque de promotion par chance est borné par --gate_alpha.
    best_agent = None
    if args.gating:
        best_net = copy.deepcopy(agent.net)
        if resumed_best is not None:
            best_net.load_state_dict(clean_state_dict(resumed_best))
            print("Meilleur modèle repris depuis le checkpoint.")
        best_agent = search_agent(best_net, eval_sims)
        # rl_best.pt existe dès le départ et correspond toujours au meilleur modèle de CE run
        save_weights(best_agent.net, best_file)
        print(f"Gating toutes les {args.gate_every} itération(s) : SPRT [{args.gate_elo0:+g}, {args.gate_elo1:+g}] Elo, "
              f"alpha {args.gate_alpha}, beta {args.gate_beta}, lots de {args.gate_batch} parties, au plus "
              f"{args.gate_max_games}. Meilleur modèle : '{best_file}'.")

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
    if ckpt is not None and "buffer" in ckpt:
        buffer.load_state_dict(ckpt["buffer"])
        print(f"Replay buffer repris : {len(buffer)} positions.")

    if args.workers == 0:
        runner = SequentialRunner(device=agent.device, fp16=False)
        print("Moteur : séquentiel (--workers 0).")
    else:
        runner = ParallelRunner(workers=args.workers, parallel_games=args.parallel_games, seed=args.seed,
                                fp16=args.fp16, device=agent.device)
        print(f"Moteur : parallèle, {runner.n_workers} workers, {args.parallel_games} parties simultanées, "
              f"inférence {'fp16' if args.fp16 else 'fp32'} | réutilisation d'arbre : "
              f"{'oui' if args.reuse_tree else 'non'} | abandon : {'calibré' if args.resign else 'non'}")

    # Rapport : reports/<nom>/metrics.jsonl (une ligne par itération), report.md en fin de run ou sur Ctrl+C
    report_dir = prepare_report_dir(args)
    recorder = RunRecorder(report_dir, agent.net, agent.device)
    recorder.launch(args, init_from=args.init_from, resumed_step=start_episode - 1,
                    total_steps=args.num_games, kind="rl",
                    rl={"lr": lr, "eval_simulations": eval_sims, "fast_simulations": args.fast_simulations,
                        "resumed_buffer": len(buffer)})
    print(f"Rapport : '{report_dir}'")

    elite = None
    if args.val_data:
        from training.evaluation import fixed_subset, legal_actions
        from training.shards import load_shard
        t0 = time.time()
        val = fixed_subset(load_shard(args.val_data, "val"), ELITE_POSITIONS, seed=0)
        elite = (*val, legal_actions(val[0]), fixed_subset(val, 5000, seed=1)[0])
        if not any(e["type"] == "elite" for e in read_events(recorder.path)):
            res = elite_yardstick(start_net, elite, agent.device)
            recorder.log("elite", role="start", data=args.val_data, **res)
            print(f"Étalon Elite ({len(val[2])} positions, modèle de départ) : top-1 {res['top1']:.3f} | "
                  f"R² value {res['value_r2']:.3f} | illégal {res['illegal_mass']:.4f} | "
                  f"symétrie {res['symmetry']:.4f} ({time.time() - t0:.0f} s)")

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
                 "resign": calibrator.state_dict(), "buffer": buffer.state_dict(), "base_lr": lr,
                 "init_from": run_init_from}
        if best_agent is not None:
            state["best_model"] = best_agent.net.state_dict()
        elif resumed_best is not None:  # lancement sans --gating : on conserve le meilleur modèle connu
            state["best_model"] = resumed_best
        tmp = ckpt_file + ".tmp"         # écriture puis renommage : un Ctrl+C pendant l'écriture ne corrompt rien
        torch.save(state, tmp)
        os.replace(tmp, ckpt_file)
        print(f"  --> Sauvegarde : '{args.save_path}' et '{ckpt_file}'")

    def match(a, b, n_games, label):
        with Progress(label, n_games) as bar:
            return play_match(a, b, n_games, opening_plies=args.eval_opening_plies, rng=eval_rng,
                              runner=runner, reuse_tree=args.reuse_tree, progress=bar)

    start_time = time.time()
    stop_reason = "erreur"
    end_episode = args.num_games          # total du run : une reprise continue jusqu'à ce total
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
                                           resign=resign, full_fraction=args.full_search_fraction,
                                           fast_simulations=args.fast_simulations, prune=args.prune_policy))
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
                    buffer.push_sparse(compact, idx, probs, z)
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
            fp_rate = None
            if args.resign:
                fp_rate, _ = calibrator.false_positive_rate(threshold) if threshold is not None else (None, 0)
                last["resign_threshold"] = "" if threshold is None else f"{threshold:.2f}"
                last["false_resign_rate"] = "" if fp_rate is None else f"{fp_rate:.3f}"
            it_event = {
                "step": iteration, "games_done": episode - 1, "games": n_games,
                "results": {k: results.count(k) for k in sorted(set(results))}, "resigned": n_resigned,
                "moves_mean": float(np.mean([r["steps"] for r in records])), "positions": positions_it,
                "buffer": len(buffer), "resign_threshold": threshold, "false_resign_rate": fp_rate,
                "seconds": {"selfplay": phase_time}}

            # Positions neuves, AVANT l'entraînement : jamais vues par le réseau entraîné (mesure honnête)
            fresh = [p for rec in records for p in rec["positions"]]
            if fresh:
                from training.evaluation import evaluate_targets, sparse_targets
                if len(fresh) > FRESH_POSITIONS:
                    pick = np.random.default_rng(iteration).choice(len(fresh), FRESH_POSITIONS, replace=False)
                    fresh = [fresh[k] for k in pick]
                it_event["fresh"] = evaluate_targets(agent.net, *sparse_targets(fresh), agent.device,
                                                     amp=agent.device.type == "cuda")

            # 2. Entraînement sur le buffer
            # La phase « valeur seule » se compte en itérations qui entraînent vraiment :
            # une itération sans pas de gradient (buffer trop petit) ne la consomme pas.
            t_phase = time.time()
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
                current_lr = lr_at(lr, (episode - 1) / end_episode, args.lr_decay, args.lr_min_ratio)
                for group in trainer.optimizer.param_groups:
                    group["lr"] = current_lr
                last["lr"] = f"{current_lr:.3g}"
                recorder.start_interval()
                for k in range(n_steps):
                    pl, vl = trainer.train_step(buffer, batch_size=args.batch_size,
                                                policy_weight=0.0 if value_only else 1.0,
                                                recorder=recorder, sample_update=k == n_steps - 1)
                    p_loss += pl
                    v_loss += vl
                p_loss /= n_steps
                v_loss /= n_steps
                recorder.maybe_flush(iteration, current_lr, args.batch_size, epoch=None, force=True,
                                     value_only=value_only, gradient_steps=n_steps)
                it_event.update(lr=current_lr, value_only=value_only)
            it_event.update(train_steps=n_steps, reuse=n_steps * args.batch_size / max(1, positions_it),
                            seconds={**it_event["seconds"], "train": time.time() - t_phase})
            last["train_steps"] = n_steps
            if n_steps:
                last.update({"value_only": int(value_only), "policy_loss": f"{p_loss:.5f}",
                             "value_loss": f"{v_loss:.5f}"})
                print(f"== Itération {iteration} : {n_steps} pas de gradient{' (valeur seule)' if value_only else ''} "
                      f"| Loss P: {p_loss:.4f} V: {v_loss:.4f}")
            else:
                print(f"== Itération {iteration} : buffer trop petit ({len(buffer)} < {args.batch_size}), pas d'entraînement")

            # 3. Gating (toutes les --gate_every itérations d'entraînement) : SPRT par lots de parties
            if best_agent is not None and n_steps > 0 and trained_iterations % args.gate_every == 0:
                t_phase = time.time()
                w = d = lo = 0
                decision = None
                while decision is None and w + d + lo < args.gate_max_games:
                    batch = min(args.gate_batch, args.gate_max_games - (w + d + lo))
                    stats = match(candidate_eval, best_agent, batch, f"Gating ({w + d + lo + batch} parties max)")
                    w, d, lo = w + stats["wins"], d + stats["draws"], lo + stats["losses"]
                    decision = sprt_decision(w, d, lo, args.gate_elo0, args.gate_elo1, args.gate_alpha, args.gate_beta)
                llr = sprt_llr(w, d, lo, args.gate_elo0, args.gate_elo1)
                promoted = decision == "H1"
                n_gate = w + d + lo
                last.update({"gate_score": f"{(w + 0.5 * d) / n_gate:.3f}", "gate_games": n_gate,
                             "gate_llr": f"{llr:.2f}", "promoted": int(promoted)})
                verdict = {"H1": "meilleur", "H0": "pas meilleur", None: "non conclu (limite de parties)"}[decision]
                print(f"  --> Gating candidat vs meilleur : {w} V / {d} N / {lo} D en {n_gate} parties | "
                      f"{format_elo(w, d, lo)} | LLR {llr:.2f} : {verdict}")
                if promoted:
                    best_agent.net.load_state_dict(agent.net.state_dict())
                    best_is_anchor = False
                    save_weights(best_agent.net, best_file)
                    promotions += 1
                print(f"  --> {'PROMU : nouveau meilleur modèle' if promoted else 'Non promu'}")
                elo, margin = elo_with_margin(w, d, lo)
                it_event["gate"] = {"wins": w, "draws": d, "losses": lo, "games": n_gate,
                                    "score": (w + 0.5 * d) / n_gate, "elo": elo, "margin": margin, "llr": llr,
                                    "decision": decision, "promoted": promoted}
                it_event["seconds"]["gate"] = time.time() - t_phase

            # 4. Évaluation
            if eval_opponents and local_iteration % args.eval_every == 0:
                t_phase = time.time()
                it_event["eval"] = {}
                for key, label, opponent in eval_opponents:
                    if key == "reference" and best_is_anchor:
                        # Match d'un modèle contre lui-même : score 0.5 garanti, inutile de le jouer
                        print(f"  --> Évaluation vs {label} : ignorée (aucune promotion, rl_best = modèle de départ)")
                        it_event["eval"][key] = {"skipped": True, "label": label}
                        continue
                    stats = match(evaluated, opponent, args.eval_games, f"Évaluation vs {label}")
                    elo, margin = elo_with_margin(stats["wins"], stats["draws"], stats["losses"])
                    it_event["eval"][key] = {**stats, "games": args.eval_games, "elo": elo, "margin": margin,
                                             "label": label}
                    last[f"eval_{key}_score"] = f"{stats['score']:.3f}"
                    verdict = " (0.5 = égalité ; > 0.5 = meilleur que la référence)" if key == "reference" else ""
                    print(f"  --> Évaluation vs {label} : {stats['wins']} V / {stats['draws']} N / "
                          f"{stats['losses']} D | score {stats['score']:.3f} | "
                          f"{format_elo(stats['wins'], stats['draws'], stats['losses'])}{verdict}")
                it_event["seconds"]["eval"] = time.time() - t_phase
                if elite is not None:
                    t_phase = time.time()
                    res = elite_yardstick(evaluated.net, elite, agent.device)
                    it_event["elite"] = res
                    it_event["seconds"]["elite"] = time.time() - t_phase
                    print(f"  --> Étalon Elite : top-1 {res['top1']:.3f} | R² value {res['value_r2']:.3f} | "
                          f"illégal {res['illegal_mass']:.4f} | symétrie {res['symmetry']:.4f}")

            # 5. Sauvegarde et journal
            save_all(episode - 1)
            it_event["promotions_total"] = promotions
            recorder.log("iteration", **it_event)
            for row in rows:
                log.writerow([row.get(col, "") for col in LOG_COLUMNS])
            log_file.flush()
        stop_reason = "terminé"
    except KeyboardInterrupt:
        stop_reason = "interrompu (Ctrl+C)"
    except Exception as e:
        stop_reason = f"erreur : {type(e).__name__}: {e}"
        raise
    finally:
        log_file.close()
        runner.close()
        recorder.stop(episode - 1, stop_reason)
        if stop_reason != "terminé":
            from tools.run_report import build_report
            print(f"Rapport partiel : {build_report(report_dir)}")

    if best_agent is not None:
        if promotions:
            print(f"\n{promotions} promotion(s) : meilleur modèle dans '{best_file}'.")
        else:
            print(f"\nAucune promotion pendant ce lancement : '{best_file}' contient toujours le meilleur modèle "
                  f"au démarrage du lancement.")
    if stop_reason != "terminé":
        print(f"\nInterrompu après la partie {episode - 1}/{end_episode}. Pour reprendre : python train.py "
              f"--save_path {args.save_path} --resume, avec les mêmes options (le run ira jusqu'à {end_episode} parties)")
        return
    print(f"\n=== ENTRAÎNEMENT TERMINÉ EN {format_duration(time.time() - start_time)} ===")
    final_model = best_file if best_agent is not None else args.save_path
    if elite is not None:
        res = elite_yardstick(best_agent.net if best_agent is not None else agent.net, elite, agent.device)
        recorder.log("elite", role="final", data=args.val_data, step=iteration, **res)
    if args.strength_eval:
        from tools.run_report import final_rl_elo
        del elite
        start_model = None                      # run parti de zéro : le réseau aléatoire n'est pas mesuré
        if args.init_from:
            start_model = args.init_from
        elif run_init_from is not None and resumed_anchor is not None:
            # reprise d'un run parti d'un modèle : l'ancre (ses poids au départ) n'existe que dans le .ckpt
            start_model = os.path.join(report_dir, "start_model.pt")
            save_weights(start_net, start_model)
        final_rl_elo(recorder.log, start_model, final_model, same=best_is_anchor, seed=args.seed or 0)
    from tools.run_report import build_report
    print(f"Rapport : {build_report(report_dir)}")


if __name__ == "__main__":
    main()
