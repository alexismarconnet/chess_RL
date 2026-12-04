"""
Adversaire UCI (Stockfish) pour l'estimation de l'Elo (evaluate_elo.py). N'importe pas torch :
utilisable dans les workers du moteur parallèle.

Chaque processus garde ses moteurs ouverts (un par couple commande/niveau) pendant toute la durée
de l'évaluation ; close_engines() les ferme.
"""
import chess
import chess.engine
from engine.mcts import SearchResult

_ENGINES = {}


def _command(cmd):
    """Commande de lancement : chemin (str) ou liste d'arguments."""
    return list(cmd) if isinstance(cmd, (list, tuple)) else cmd


def _key(cmd, elo):
    return (tuple(cmd) if isinstance(cmd, (list, tuple)) else (cmd,), elo)


def get_engine(cmd, elo):
    """Moteur UCI bridé à `elo` (UCI_LimitStrength + UCI_Elo), 1 thread, 16 Mo de hash."""
    key = _key(cmd, elo)
    engine = _ENGINES.get(key)
    if engine is None:
        engine = chess.engine.SimpleEngine.popen_uci(_command(cmd))
        options = {}
        if "Threads" in engine.options:
            options["Threads"] = 1
        if "Hash" in engine.options:
            options["Hash"] = 16
        if elo is not None:
            options["UCI_LimitStrength"] = True
            options["UCI_Elo"] = int(elo)
        engine.configure(options)
        _ENGINES[key] = engine
    return engine


def uci_player(cmd, elo, movetime: float):
    """Joueur (format de engine.games) : coup du moteur UCI avec un temps fixe par coup."""
    limit = chess.engine.Limit(time=movetime)

    def player(board, temperature, add_noise, root, **_):
        result = get_engine(cmd, elo).play(board, limit)
        return SearchResult(result.move, None, None, 0.0)
        yield  # noqa  (fait de cette fonction un générateur)
    return player


def engine_info(cmd):
    """(nom du moteur, Elo minimal, Elo maximal) ; bornes None si le moteur n'a pas l'option UCI_Elo."""
    engine = chess.engine.SimpleEngine.popen_uci(_command(cmd))
    try:
        name = engine.id.get("name", "moteur UCI")
        opt = engine.options.get("UCI_Elo")
        if opt is None or "UCI_LimitStrength" not in engine.options:
            return name, None, None
        return name, int(opt.min), int(opt.max)
    finally:
        engine.quit()


def close_engines():
    """Ferme tous les moteurs ouverts par ce processus."""
    for engine in _ENGINES.values():
        try:
            engine.quit()
        except Exception:
            try:
                engine.close()
            except Exception:
                pass
    _ENGINES.clear()
