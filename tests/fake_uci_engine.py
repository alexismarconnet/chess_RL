"""
Faux moteur UCI minimal pour les tests (Stockfish n'est pas requis) : annonce UCI_LimitStrength / UCI_Elo
comme Stockfish et joue le premier coup légal dans l'ordre alphabétique UCI.
Lancement : python tests/fake_uci_engine.py
"""
import sys
import chess


def main():
    board = chess.Board()
    for line in sys.stdin:
        tokens = line.split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "uci":
            print("id name FakeFish")
            print("option name Threads type spin default 1 min 1 max 1024")
            print("option name Hash type spin default 16 min 1 max 33554432")
            print("option name UCI_LimitStrength type check default false")
            print("option name UCI_Elo type spin default 1320 min 1320 max 3190")
            print("uciok")
        elif cmd == "isready":
            print("readyok")
        elif cmd == "position":
            if tokens[1] == "startpos":
                board = chess.Board()
                rest = tokens[2:]
            else:
                idx = tokens.index("moves") if "moves" in tokens else len(tokens)
                board = chess.Board(" ".join(tokens[2:idx]))
                rest = tokens[idx:]
            for uci in rest[1:] if rest and rest[0] == "moves" else []:
                board.push_uci(uci)
        elif cmd == "go":
            moves = sorted(m.uci() for m in board.legal_moves)
            print(f"bestmove {moves[0] if moves else '0000'}")
        elif cmd == "quit":
            break
        sys.stdout.flush()


if __name__ == "__main__":
    main()
