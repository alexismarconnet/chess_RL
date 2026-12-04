"""
Mesure la vitesse du self-play : séquentiel (Trainer.play_self_game) contre moteur parallèle.

Exemples :
  python -m tools.bench_selfplay --model saved_models/supervised.pt --mode seq --games 2
  python -m tools.bench_selfplay --model saved_models/supervised.pt --mode par --games 64 --workers 8 --fp16
"""
import argparse
import time
from agent import MCTSAgent
from environment import ChessEnvironment
from training import ReplayBuffer, Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--mode", choices=["seq", "par"], default="par")
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--num_simulations", type=int, default=200)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--parallel_games", type=int, default=64)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--reuse_tree", action="store_true")
    parser.add_argument("--batch_wait", type=float, default=0.002)
    parser.add_argument("--full_fraction", type=float, default=1.0,
                        help="Part des coups en recherche complète (enregistrés) ; les autres en recherche rapide.")
    parser.add_argument("--fast_simulations", type=int, default=None, help="Défaut : num_simulations / 4.")
    parser.add_argument("--prune", action="store_true", help="Élaguer les cibles pi (recherches complètes).")
    args = parser.parse_args()

    if args.fast_simulations is None:
        args.fast_simulations = max(1, args.num_simulations // 4)
    if args.mode == "par":
        from engine.parallel import ParallelRunner, selfplay_spec
        runner = ParallelRunner(workers=args.workers, parallel_games=args.parallel_games, fp16=args.fp16,
                                batch_wait=args.batch_wait)
    agent = MCTSAgent(num_simulations=args.num_simulations, fp16=args.fp16)
    if args.model:
        agent.load(args.model)

    start = time.time()
    positions = 0
    moves = 0
    if args.mode == "seq":
        buffer = ReplayBuffer(100_000)
        trainer = Trainer(agent)
        for _ in range(args.games):
            _, _, n = trainer.play_self_game(ChessEnvironment(), buffer, max_steps=args.max_steps,
                                             reuse_tree=args.reuse_tree, full_fraction=args.full_fraction,
                                             fast_simulations=args.fast_simulations, prune=args.prune)
            positions += n
        moves = None
    else:
        specs = [selfplay_spec("net", agent.search_config(), max_steps=args.max_steps, reuse_tree=args.reuse_tree,
                               full_fraction=args.full_fraction, fast_simulations=args.fast_simulations,
                               prune=args.prune)
                 for _ in range(args.games)]
        records = runner.run(specs, {"net": agent.model})
        positions = sum(len(r["positions"]) for r in records)
        moves = sum(r["steps"] for r in records)
        print("serveur :", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in runner.stats.items()},
              "| lot moyen", round(runner.stats["items"] / max(1, runner.stats["calls"])))
        runner.close()
    elapsed = time.time() - start
    played = f"{moves} coups joués | " if moves is not None else ""
    print(f"{args.mode} | {args.games} parties | {played}{positions} positions enregistrées | {elapsed:.1f} s | "
          f"{3600 * args.games / elapsed:.0f} parties/h | {positions / elapsed:.1f} positions enregistrées/s")


if __name__ == "__main__":
    main()
