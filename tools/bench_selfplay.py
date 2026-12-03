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
    args = parser.parse_args()

    if args.mode == "par":
        from engine.parallel import ParallelRunner, selfplay_spec
        runner = ParallelRunner(workers=args.workers, parallel_games=args.parallel_games, fp16=args.fp16,
                                batch_wait=args.batch_wait)
    agent = MCTSAgent(num_simulations=args.num_simulations, fp16=args.fp16)
    if args.model:
        agent.load(args.model)

    start = time.time()
    positions = 0
    if args.mode == "seq":
        buffer = ReplayBuffer(100_000)
        trainer = Trainer(agent)
        for _ in range(args.games):
            _, _, n = trainer.play_self_game(ChessEnvironment(), buffer, max_steps=args.max_steps,
                                             reuse_tree=args.reuse_tree)
            positions += n
    else:
        specs = [selfplay_spec("net", agent.search_config(), max_steps=args.max_steps, reuse_tree=args.reuse_tree)
                 for _ in range(args.games)]
        records = runner.run(specs, {"net": agent.model})
        positions = sum(len(r["positions"]) for r in records)
        print("serveur :", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in runner.stats.items()},
              "| lot moyen", round(runner.stats["items"] / max(1, runner.stats["calls"])))
        runner.close()
    elapsed = time.time() - start
    print(f"{args.mode} | {args.games} parties | {positions} positions | {elapsed:.1f} s | "
          f"{3600 * args.games / elapsed:.0f} parties/h | {positions / elapsed:.1f} coups/s | "
          f"~{positions * args.num_simulations / elapsed:.0f} simulations/s")


if __name__ == "__main__":
    main()
