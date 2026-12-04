"""
Statistiques de matchs (sans torch) : Elo à partir de scores, marges d'erreur, et test séquentiel (SPRT)
utilisé par le gating de train.py.
"""
import math


def elo_from_score(score: float) -> float:
    """Écart d'Elo correspondant à un score (0 < score < 1) : -400 · log10(1/score - 1)."""
    return -400.0 * math.log10(1.0 / score - 1.0)


def expected_score(rating: float, opponent: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))


def estimate_elo(results):
    """
    results : [(Elo de l'adversaire, points obtenus, parties)] (victoire 1, nulle 0,5).
    Renvoie (Elo, marge à 95 %), ou (None, None) si tous les points ou aucun ont été marqués
    (l'Elo n'est alors borné que d'un côté).
    """
    points = sum(p for _, p, _ in results)
    games = sum(n for _, _, n in results)
    if games == 0 or points <= 0 or points >= games:
        return None, None

    def excess(r):   # décroissante en r
        return points - sum(n * expected_score(r, ri) for ri, _, n in results)

    lo, hi = -2000.0, 6000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if excess(mid) > 0:
            lo = mid
        else:
            hi = mid
    elo = (lo + hi) / 2
    info = (math.log(10) / 400.0) ** 2 * sum(n * expected_score(elo, ri) * (1 - expected_score(elo, ri))
                                             for ri, _, n in results)
    return elo, 1.96 / math.sqrt(info)


def elo_with_margin(wins: int, draws: int, losses: int):
    """
    Écart d'Elo (A - B) d'après un résultat V / N / D, et sa marge à 95 % (variance réelle des parties,
    nulles comprises). Renvoie (None, None) si le score vaut 0 ou 1 (écart non borné).
    """
    n = wins + draws + losses
    if n == 0:
        return None, None
    score = (wins + 0.5 * draws) / n
    if score <= 0 or score >= 1:
        return None, None
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / n
    se = math.sqrt(var / n)
    # dérivée de l'Elo par rapport au score : 400 / (ln 10 · s (1 - s))
    slope = 400.0 / (math.log(10) * score * (1 - score))
    return elo_from_score(score), 1.96 * se * slope


def format_elo(wins: int, draws: int, losses: int) -> str:
    """« +35 ± 60 Elo » (ou « hors échelle » si le score vaut 0 ou 1)."""
    elo, margin = elo_with_margin(wins, draws, losses)
    return "Elo hors échelle (score 0 ou 1)" if elo is None else f"{elo:+.0f} ± {margin:.0f} Elo"


def sprt_llr(wins: int, draws: int, losses: int, elo0: float, elo1: float) -> float:
    """
    Log-rapport de vraisemblance du SPRT « H1 : écart = elo1 » contre « H0 : écart = elo0 »
    (approximation normale de Van den Bergh, utilisée par Fishtest pour les parties avec nulles).
    """
    n = wins + draws + losses
    if n == 0:
        return 0.0
    score = (wins + 0.5 * draws) / n
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / n
    if var <= 0:   # toutes les parties ont le même résultat : variance minimale pour rester défini
        var = 1.0 / (4 * n)
    s0, s1 = expected_score(elo0, 0.0), expected_score(elo1, 0.0)
    return n * (s1 - s0) * (2 * score - s0 - s1) / (2 * var)


def sprt_bounds(alpha: float, beta: float):
    """Bornes (basse, haute) du LLR : sous la basse on accepte H0, au-dessus de la haute on accepte H1."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def sprt_decision(wins: int, draws: int, losses: int, elo0: float, elo1: float, alpha: float, beta: float):
    """"H1" (le candidat est meilleur d'au moins ~elo1), "H0" (pas meilleur que elo0), ou None (continuer)."""
    llr = sprt_llr(wins, draws, losses, elo0, elo1)
    lower, upper = sprt_bounds(alpha, beta)
    if llr >= upper:
        return "H1"
    if llr <= lower:
        return "H0"
    return None
