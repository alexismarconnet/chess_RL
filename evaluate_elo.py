"""
Estimation de l'Elo du bot contre Stockfish bridé (UCI_LimitStrength + UCI_Elo) à plusieurs niveaux.

L'Elo retenu est celui qui explique le mieux l'ensemble des résultats (maximum de vraisemblance) :
R tel que  somme des scores obtenus = somme des scores attendus,  avec  E = 1 / (1 + 10^((Ri - R) / 400))
contre un adversaire d'Elo Ri. Marge à 95 % : ±1,96 / sqrt(I),  I = (ln 10 / 400)² · Σ nᵢ Eᵢ (1 - Eᵢ).

Exemple :
    python evaluate_elo.py --model saved_models/rl_sup_best.pt --stockfish ~/stockfish/stockfish
"""
import argparse
import csv
import glob
import os
import random
import shutil
from datetime import datetime
from agent import MCTSAgent
from evaluate import make_opening
from engine.parallel import (ParallelRunner, SequentialRunner, match_spec, mcts_player_spec, uci_player_spec)
from engine.progress import Progress
from engine.stats import elo_from_score, estimate_elo
from engine.uci import close_engines, engine_info

DEFAULT_CSV = "logs/elo_results.csv"
INSTALL_HELP = (
    "Stockfish introuvable. Installation testée sous Ubuntu 20.04 / WSL2 (le paquet apt, Stockfish 11, est trop "
    "ancien ; les binaires officiels récents demandent une glibc plus récente) :\n"
    "  1. mkdir -p ~/stockfish/lib && cd ~/stockfish\n"
    "  2. wget https://github.com/official-stockfish/Stockfish/releases/download/sf_17/stockfish-ubuntu-x86-64-avx2.tar\n"
    "     tar -xf stockfish-ubuntu-x86-64-avx2.tar --strip-components=1\n"
    "  3. Stockfish 17 demande GLIBCXX 3.4.29+ : copier la libstdc++ de miniforge/conda\n"
    "     cp ~/miniforge3/lib/libstdc++.so.6 ~/miniforge3/lib/libgcc_s.so.1 ~/stockfish/lib/\n"
    "  4. script d'appel ~/stockfish/stockfish :\n"
    "       #!/bin/sh\n"
    "       DIR=$(dirname \"$(readlink -f \"$0\")\")\n"
    "       LD_LIBRARY_PATH=\"$DIR/lib\" exec \"$DIR/stockfish-ubuntu-x86-64-avx2\" \"$@\"\n"
    "     puis chmod +x ~/stockfish/stockfish\n"
    "  5. relancez (le script est trouvé automatiquement dans ~/stockfish/, ou via --stockfish)"
)


# ----------------------------------------------------------------------------
# Parties
# ----------------------------------------------------------------------------
def find_stockfish(path: str = None):
    """Chemin de Stockfish : --stockfish, sinon `stockfish` dans le PATH, sinon ~/stockfish/stockfish*."""
    if path:
        path = os.path.expanduser(path)
        return path if os.path.isfile(path) else shutil.which(path)
    found = shutil.which("stockfish")
    if found:
        return found
    candidates = sorted(p for p in glob.glob(os.path.expanduser("~/stockfish/stockfish*"))
                        if os.path.isfile(p) and os.access(p, os.X_OK))
    return candidates[0] if candidates else None


def play_levels(agent, engine_cmd, levels, games_per_level, movetime, runner, opening_plies=4, max_plies=300,
                rng=None, progress=None):
    """
    Joue `games_per_level` parties du bot contre le moteur à chaque niveau, par paires d'ouvertures
    (même ouverture aléatoire, couleurs inversées). Renvoie {niveau: (victoires, nulles, défaites)} du point
    de vue du bot.
    """
    rng = rng or random.Random()
    bot = mcts_player_spec("bot", agent.search_config())
    specs, meta = [], []
    openings = {level: None for level in levels}
    for g in range(games_per_level):
        bot_white = (g % 2 == 0)
        for level in levels:
            if bot_white:
                openings[level] = make_opening(opening_plies, rng)
            sf = uci_player_spec(engine_cmd, level, movetime)
            specs.append(match_spec(bot if bot_white else sf, sf if bot_white else bot, openings[level], max_plies))
            meta.append((level, bot_white))
    results = runner.run(specs, {"bot": agent.net}, progress=progress)

    tally = {level: [0, 0, 0] for level in levels}
    for result, (level, bot_white) in zip(results, meta):
        if result == "1/2-1/2":
            tally[level][1] += 1
        elif (result == "1-0") == bot_white:
            tally[level][0] += 1
        else:
            tally[level][2] += 1
    return {level: tuple(t) for level, t in tally.items()}


def suggest_levels(tally, min_elo, max_elo):
    """Niveaux plus adaptés quand le bot gagne (ou perd) presque tout."""
    scores = {lv: (w + 0.5 * d) / max(1, w + d + l) for lv, (w, d, l) in tally.items()}
    if all(s >= 0.9 for s in scores.values()):
        top = max(tally)
        return [min(max_elo, top + k) for k in (200, 500, 800)]
    if all(s <= 0.1 for s in scores.values()):
        low = min(tally)
        return [max(min_elo, low - k) for k in (800, 500, 200)]
    return None


def append_csv(path, row: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def measure_elo(agent, model_name: str, engine_path: str, engine_name: str, levels, games: int, movetime: float,
                workers=None, parallel_games: int = 64, fp16: bool = True, seed=None, opening_plies: int = 4,
                max_plies: int = 300, csv_path: str = DEFAULT_CSV) -> dict:
    """
    Joue `games` parties par niveau contre le moteur, estime l'Elo et l'ajoute à `csv_path` (si non vide).
    Renvoie {engine, levels, tally {niveau: (V, N, D)}, elo, margin, num_simulations, movetime, games_per_level}
    (elo et margin valent None si le bot a marqué tous les points ou aucun).
    """
    if workers == 0:
        runner = SequentialRunner(device=agent.device, fp16=False)
    else:
        runner = ParallelRunner(workers=workers, parallel_games=parallel_games, seed=seed, fp16=fp16,
                                device=agent.device)
    try:
        with Progress("Elo", games * len(levels)) as bar:
            tally = play_levels(agent, engine_path, levels, games, movetime, runner, opening_plies=opening_plies,
                                max_plies=max_plies, rng=random.Random(seed), progress=bar)
    finally:
        runner.close()
        close_engines()
    results = [(lv, tally[lv][0] + 0.5 * tally[lv][1], sum(tally[lv])) for lv in levels]
    elo, margin = estimate_elo(results)
    if csv_path:
        append_csv(csv_path, {
            "date": f"{datetime.now():%Y-%m-%d %H:%M}", "model": model_name,
            "num_simulations": agent.num_simulations, "engine": engine_name, "movetime": movetime,
            "games_per_level": games,
            "results": ";".join(f"{lv}:{'/'.join(map(str, tally[lv]))}" for lv in levels),
            "elo": "" if elo is None else f"{elo:.0f}", "margin95": "" if margin is None else f"{margin:.0f}",
        })
    return {"engine": engine_name, "levels": list(levels), "tally": {lv: tuple(tally[lv]) for lv in levels},
            "elo": elo, "margin": margin, "num_simulations": agent.num_simulations, "movetime": movetime,
            "games_per_level": games}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Estime l'Elo d'un modèle contre Stockfish bridé à plusieurs niveaux.")
    parser.add_argument("--model", type=str, required=True, help="Poids du modèle évalué (ex : saved_models/rl_sup_best.pt).")
    parser.add_argument("--num_simulations", type=int, default=200, help="Simulations MCTS par coup du bot.")
    parser.add_argument("--stockfish", type=str, default=None,
                        help="Chemin de Stockfish (défaut : `stockfish` dans le PATH, sinon ~/stockfish/stockfish*).")
    parser.add_argument("--levels", type=str, default="1400,1800,2200", help="Niveaux UCI_Elo de Stockfish, séparés par des virgules.")
    parser.add_argument("--games", type=int, default=60, help="Parties par niveau (nombre pair : paires de couleurs).")
    parser.add_argument("--movetime", type=float, default=0.1, help="Temps de Stockfish par coup, en secondes.")
    parser.add_argument("--opening_plies", type=int, default=4,
                        help="Demi-coups aléatoires d'ouverture (nombre pair), communs à chaque paire.")
    parser.add_argument("--max_plies", type=int, default=300, help="Demi-coups max par partie (au-delà : nulle).")
    parser.add_argument("--workers", type=int, default=None, help="Processus CPU du moteur parallèle (0 = séquentiel).")
    parser.add_argument("--parallel_games", type=int, default=64, help="Parties jouées simultanément.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Inférence rapide du bot (GPU).")
    parser.add_argument("--seed", type=int, default=None, help="Graine des ouvertures.")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV, help="Fichier où ajouter le résultat.")
    args = parser.parse_args(argv)
    if args.opening_plies % 2:
        parser.error("--opening_plies doit être pair (chaque camp joue autant de coups aléatoires).")

    try:
        levels = sorted({int(x) for x in args.levels.split(",") if x.strip()})
    except ValueError:
        parser.error("--levels : liste d'entiers attendue, ex : 1400,1800,2200")
    if not levels:
        parser.error("--levels : au moins un niveau.")
    if args.games < 1:
        parser.error("--games doit être >= 1.")
    if args.games % 2:
        print("Attention : --games est impair ; la dernière ouverture n'est jouée qu'avec une couleur.")

    engine_path = find_stockfish(args.stockfish)
    if engine_path is None:
        parser.error(INSTALL_HELP)
    name, min_elo, max_elo = engine_info(engine_path)
    if min_elo is None:
        parser.error(f"{name} ne propose pas UCI_LimitStrength / UCI_Elo : impossible de le brider à un Elo.")
    bad = [lv for lv in levels if not min_elo <= lv <= max_elo]
    if bad:
        parser.error(f"Niveaux hors de la plage de {name} ({min_elo}-{max_elo}) : {bad}")

    agent = MCTSAgent(num_simulations=args.num_simulations, temperature=0.0)
    if not agent.load(args.model):
        parser.error(f"Modèle introuvable : {args.model}")

    total = args.games * len(levels)
    print(f"Modèle : {args.model} ({agent.net.num_blocks} blocs x {agent.net.hidden_dim} canaux, "
          f"{args.num_simulations} simulations/coup)")
    print(f"Adversaire : {name}, niveaux {', '.join(map(str, levels))}, {args.movetime:g} s/coup | "
          f"{args.games} parties par niveau ({total} au total)")

    measured = measure_elo(agent, args.model, engine_path, name, levels, args.games, args.movetime,
                           workers=args.workers, parallel_games=args.parallel_games, fp16=args.fp16, seed=args.seed,
                           opening_plies=args.opening_plies, max_plies=args.max_plies, csv_path=args.csv)
    tally, elo, margin = measured["tally"], measured["elo"], measured["margin"]

    print(f"\n{'Niveau':>7} | {'V':>4} {'N':>4} {'D':>4} | {'score':>6} | Elo impliqué")
    results = []
    for level in levels:
        w, d, l = tally[level]
        n = w + d + l
        score = (w + 0.5 * d) / n
        implied = (f"{level + elo_from_score(score):.0f}" if 0 < score < 1
                   else (f"> {level}" if score >= 1 else f"< {level}"))
        print(f"{level:>7} | {w:>4} {d:>4} {l:>4} | {score:>6.3f} | {implied}")
        results.append((level, w + 0.5 * d, n))
    if elo is None:
        verdict = (f"Elo estimé : supérieur à {max(levels)}" if sum(r[1] for r in results) > 0
                   else f"Elo estimé : inférieur à {min(levels)}")
        print(f"\n{verdict} (tous les points ou aucun : pas d'estimation chiffrée).")
    else:
        print(f"\nElo estimé : {elo:.0f} ± {margin:.0f} (95 %), à {args.num_simulations} simulations, "
              f"{name} {args.movetime:g} s/coup")
    suggestion = suggest_levels(tally, min_elo, max_elo)
    if suggestion:
        all_lost = all((w + 0.5 * d) / (w + d + l) <= 0.1 for w, d, l in tally.values())
        if all_lost and min(levels) == min_elo:
            print(f"Le bot est plus faible que le niveau minimal de {name} ({min_elo}) : impossible de l'ancrer plus bas.")
        else:
            print(f"Scores extrêmes : l'estimation est une extrapolation. Relancez avec --levels "
                  f"{','.join(map(str, sorted(set(suggestion))))}")
    print("Rappel : échelle UCI_Elo de Stockfish (classement entre moteurs, ±100 environ), "
          "pas un Elo Lichess ou FIDE. À comparer entre modèles avec les mêmes réglages.")

    print(f"Résultat ajouté à {args.csv}")
    return elo, margin, tally


if __name__ == "__main__":
    main()
