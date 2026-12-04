"""
Rapport de fin d'entraînement RL (train.py) : reports/<nom>/report.md (tableau de bord), report.json, charts/*.svg.

Construit à partir de metrics.jsonl par tools.run_report.build_report (choisi d'après le champ "kind" du lancement).
Régénération après coup : python -m tools.run_report --rebuild reports/<nom>
"""
import json
import os
import statistics
import time
from tools.run_report import BAD, NA, OK, WARN, _duration, _get, _launch_pairs, _n, _num, _pct
from tools.svg_charts import bar_chart, line_chart, stacked_bar_chart
from training.run_metrics import _clean

# Catégories de résultats du self-play (ordre et couleurs des barres empilées)
CATEGORIES = [("white", "Blancs gagnent", "#f59e0b"), ("black", "Noirs gagnent", "#1f2937"),
              ("resign", "abandons", "#9333ea"), ("draw", "nulles", "#60a5fa"), ("max_steps", "coupées (max_steps)", "#dc2626")]
DRAW_LABELS = {"draw_repetition": "répétition", "draw_50moves": "50 coups", "draw_stalemate": "pat",
               "draw_insufficient": "matériel insuffisant", "draw": "autre"}


def categorize(results: dict) -> dict:
    """{résultat: nombre} -> {catégorie: nombre} (white / black = gain sur l'échiquier, resign = gain par abandon)."""
    out = {k: 0 for k, _, _ in CATEGORIES}
    for r, c in results.items():
        if r.endswith("_resign"):
            out["resign"] += c
        elif r.startswith("white_win"):
            out["white"] += c
        elif r.startswith("black_win"):
            out["black"] += c
        elif r == "max_steps":
            out["max_steps"] += c
        else:
            out["draw"] += c
    return out


def _last_quarter(items):
    return items[len(items) - max(1, len(items) // 4):] if items else []


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _ref_eval(it):
    """Évaluation contre la référence d'une itération : dict, {"skipped": True}, ou None."""
    return _get(it, "eval", "reference")


# ============================================================================
# Verdict
# ============================================================================
def rl_verdict_rules(events) -> list:
    its = [e for e in events if e["type"] == "iteration"]
    train = [e for e in events if e["type"] == "train"]
    launch = next((e for e in events if e["type"] == "launch"), {})
    args = launch.get("args") or {}
    rules = []

    # 1. Stabilité numérique
    bad = [e for e in train if e.get("policy_loss") is None or e.get("value_loss") is None]
    skipped = sum(e.get("skipped_steps") or 0 for e in train)
    if not train:
        rules.append((NA, "Pas de nan ni de gradient non fini", "aucun entraînement", "0"))
    else:
        rules.append((BAD if bad or skipped else OK, "Pas de nan ni de gradient non fini",
                      f"{len(bad)} itération(s) nan, {skipped} pas à gradient non fini", "0"))

    # 2. Progrès contre la référence (dernière évaluation)
    evals = [(it["step"], _ref_eval(it)) for it in its if _ref_eval(it) is not None]
    label = "Progrès contre la référence (dernière évaluation, Elo à 95 %)"
    if not evals:
        rules.append((NA, label, "pas d'évaluation contre la référence", "borne basse > 0"))
    else:
        step, ev = evals[-1]
        if ev.get("skipped"):
            rules.append((WARN, label, f"itération {step} : aucune promotion, rl_best = modèle de départ",
                          "borne basse > 0"))
        elif ev.get("elo") is None:
            rules.append((OK if ev.get("score", 0) >= 1 else BAD, label,
                          f"itération {step} : score {_pct(ev.get('score'))}", "borne basse > 0"))
        else:
            elo, margin = ev["elo"], ev.get("margin") or 0
            status = OK if elo - margin > 0 else BAD if elo + margin < 0 else WARN
            rules.append((status, label, f"itération {step} : {elo:+.0f} ± {margin:.0f} Elo "
                                         f"(score {_pct(ev.get('score'))}, {ev.get('games')} parties)",
                          "borne basse > 0"))

    # 3. Promotions (gating)
    if args.get("gating"):
        gates = [it for it in its if it.get("gate")]
        promos = sum(1 for it in gates if it["gate"].get("promoted"))
        rules.append((NA if not gates else OK if promos else WARN, "Au moins une promotion (gating)",
                      f"{promos} promotion(s) en {len(gates)} gating(s)", "≥ 1"))

    # 4. Self-play non dégénéré (dernier quart)
    quarter = _last_quarter(its)
    if quarter:
        cats = {k: sum(categorize(it.get("results") or {})[k] for it in quarter) for k, _, _ in CATEGORIES}
        games = max(1, sum(cats.values()))
        cut, draws = cats["max_steps"] / games, (cats["draw"] + cats["max_steps"]) / games
        rules.append((OK if cut < 0.10 and draws < 0.80 else WARN, "Self-play non dégénéré (dernier quart)",
                      f"coupées {_pct(cut)}, nulles + coupées {_pct(draws)}", "coupées < 10 %, nulles < 80 %"))
    else:
        rules.append((NA, "Self-play non dégénéré (dernier quart)", "aucune itération", "coupées < 10 %, nulles < 80 %"))

    # 5. Value utile sur les positions neuves
    r2 = _median([_get(it, "fresh", "value_r2") for it in quarter])
    rules.append((NA if r2 is None else OK if r2 > 0 else WARN,
                  "La value prédit les résultats des parties neuves (R², médiane du dernier quart)",
                  _num(r2, "{:.3f}"), "> 0"))

    # 6. Sur-apprentissage du buffer : écart perte V (positions neuves − lots d'entraînement) qui grandit
    train_by_it = {e["step"]: e for e in train}
    gaps = [(it["step"], _get(it, "fresh", "value_mse") - train_by_it[it["step"]]["value_loss"])
            for it in its if _get(it, "fresh", "value_mse") is not None
            and _get(train_by_it.get(it["step"]), "value_loss") is not None]
    if len(gaps) >= 4:
        half = gaps[len(gaps) // 2:]
        before, after = statistics.mean(g for _, g in half[:len(half) // 2]), statistics.mean(g for _, g in half[len(half) // 2:])
        rules.append((WARN if after - before > 0.05 else OK, "Pas de sur-apprentissage du buffer (écart V neuves − entraînement)",
                      f"{before:+.3f} → {after:+.3f}", "hausse < 0,05"))
    else:
        rules.append((NA, "Pas de sur-apprentissage du buffer (écart V neuves − entraînement)",
                      "moins de 4 itérations entraînées", "hausse < 0,05"))

    # 7. Taille des mises à jour
    half = [e for e in train[len(train) // 2:] if e.get("update_ratio")]
    if half:
        med = {g: _median(e["update_ratio"].get(g) for e in half) for g in half[-1]["update_ratio"]}
        out = [g for g, v in med.items() if v is not None and not 1e-4 <= v <= 1e-2]
        rules.append((WARN if out else OK, "Ratio mise à jour / poids par pas (2e moitié, médiane)",
                      ", ".join(f"{g} {v:.1e}" for g, v in med.items() if v is not None), "entre 1e-4 et 1e-2"))
    else:
        rules.append((NA, "Ratio mise à jour / poids par pas (2e moitié, médiane)", "non mesuré", "entre 1e-4 et 1e-2"))

    # 8. Faux abandons
    if args.get("resign"):
        fp = next((it["false_resign_rate"] for it in reversed(its) if it.get("false_resign_rate") is not None), None)
        rules.append((NA if fp is None else OK if fp <= 0.05 else WARN, "Faux abandons (parties de contrôle)",
                      _pct(fp), "≤ 5 %"))

    # 9. Étalon Elite
    start = next((e for e in events if e["type"] == "elite" and e.get("role") == "start"), None)
    last = next((e for e in reversed(events) if e["type"] == "elite" and e.get("role") == "final"), None) \
        or next((it["elite"] for it in reversed(its) if it.get("elite")), None)
    if start and last and start.get("value_r2") is not None and last.get("value_r2") is not None:
        drop = start["value_r2"] - last["value_r2"]
        rules.append((OK if drop <= 0.05 else WARN, "Étalon Elite : la value ne s'effondre pas sur des parties humaines",
                      f"R² {start['value_r2']:.3f} → {last['value_r2']:.3f}", "baisse ≤ 0,05"))
    return rules


# ============================================================================
# Graphiques
# ============================================================================
def _xy(items, *path):
    return [it["step"] for it in items], [_get(it, *path) for it in items]


def _line(items, path, name, dashed=False, scale=1.0):
    xs, ys = _xy(items, *path)
    return {"name": name, "x": xs, "y": [None if y is None else y * scale for y in ys], "dashed": dashed}


def write_rl_charts(events, chart_dir) -> dict:
    os.makedirs(chart_dir, exist_ok=True)
    charts = {}

    def save(key, svg):
        with open(os.path.join(chart_dir, f"{key}.svg"), "w", encoding="utf-8") as f:
            f.write(svg)
        charts[key] = f"charts/{key}.svg"

    its = [e for e in events if e["type"] == "iteration"]
    train = [e for e in events if e["type"] == "train"]
    promotions = [it["step"] for it in its if _get(it, "gate", "promoted")]
    x_label = "itération"

    # Progrès : Elo contre la référence (± marge) et gating
    ev = [it for it in its if _ref_eval(it) is not None and not _ref_eval(it).get("skipped")]
    if ev:
        lo = [None if _get(it, "eval", "reference", "elo") is None else
              it["eval"]["reference"]["elo"] - (it["eval"]["reference"].get("margin") or 0) for it in ev]
        hi = [None if _get(it, "eval", "reference", "elo") is None else
              it["eval"]["reference"]["elo"] + (it["eval"]["reference"].get("margin") or 0) for it in ev]
        xs = [it["step"] for it in ev]
        save("eval", line_chart([_line(ev, ("eval", "reference", "elo"), "Elo contre la référence"),
                                 {"name": "borne basse (95 %)", "x": xs, "y": lo, "dashed": True},
                                 {"name": "borne haute (95 %)", "x": xs, "y": hi, "dashed": True}],
                                "Progrès : Elo du modèle évalué contre la référence", "Elo", x_label,
                                hlines=[(0, "même force")], vlines=promotions, vline_label="promotion"))
    gates = [it for it in its if it.get("gate")]
    if gates:
        save("gate", line_chart([_line(gates, ("gate", "elo"), "Elo du candidat contre rl_best")],
                                "Gating : candidat contre meilleur modèle", "Elo", x_label,
                                hlines=[(0, "même force")], vlines=promotions, vline_label="promotion"))

    # Self-play
    if its:
        cats = [categorize(it.get("results") or {}) for it in its]
        totals = [max(1, sum(c.values())) for c in cats]
        save("results", stacked_bar_chart([it["step"] for it in its],
                                          [{"name": name, "color": color,
                                            "values": [100 * c[k] / t for c, t in zip(cats, totals)]}
                                           for k, name, color in CATEGORIES],
                                          "Résultats du self-play", "% des parties", x_label))
        save("length", line_chart([_line(its, ("moves_mean",), "demi-coups par partie (hors ouverture)")],
                                  "Longueur moyenne des parties de self-play", "demi-coups", x_label))

    # Pertes : lots d'entraînement et positions neuves
    fresh = [it for it in its if it.get("fresh")]
    if train or fresh:
        save("loss_policy", line_chart([_line(train, ("policy_loss",), "entraînement (lots du buffer)"),
                                        _line(fresh, ("fresh", "policy_loss"), "positions neuves"),
                                        _line(fresh, ("fresh", "target_entropy"), "plancher : entropie de π", dashed=True)],
                                       "Perte policy (P)", "entropie croisée", x_label))
        zero = [_get(it, "fresh", "value_mse_zero") for it in fresh if _get(it, "fresh", "value_mse_zero") is not None]
        save("loss_value", line_chart([_line(train, ("value_loss",), "entraînement (lots du buffer)"),
                                       _line(fresh, ("fresh", "value_mse"), "positions neuves")],
                                      "Perte value (V)", "MSE", x_label,
                                      hlines=[(statistics.mean(zero), "référence « toujours 0 »")] if zero else ()))
    if fresh:
        save("search_kl", line_chart([_line(fresh, ("fresh", "search_kl"), "KL(π MCTS ‖ policy du réseau)")],
                                     "Apport de la recherche sur la policy du réseau", "nats", x_label))
    elite_its = [it for it in its if it.get("elite")]
    if fresh or elite_its:
        save("value_r2", line_chart([_line(fresh, ("fresh", "value_r2"), "positions neuves (self-play)"),
                                     _line(elite_its, ("elite", "value_r2"), "étalon Elite (parties humaines)")],
                                    "R² de la value (0 = pas mieux que « toujours la moyenne »)", "R²", x_label,
                                    hlines=[(0, "0")]))
    if elite_its:
        start = next((e for e in events if e["type"] == "elite" and e.get("role") == "start"), None)
        save("elite", line_chart([_line(elite_its, ("elite", "top1"), "top-1"),
                                  _line(elite_its, ("elite", "top3"), "top-3", dashed=True)],
                                 "Étalon Elite : précision de la policy sur des parties humaines", "part des positions",
                                 x_label, hlines=[(start["top1"], "top-1 au départ")] if start and start.get("top1") else ()))

    # Optimisation
    if train:
        save("lr", line_chart([_line(train, ("lr",), "lr")], "Taux d'apprentissage", "lr", x_label))
        if any(e.get("grad_norm_mean") is not None for e in train):
            save("grad", line_chart([_line(train, ("grad_norm_mean",), "moyenne"),
                                     _line(train, ("grad_norm_max",), "maximum", dashed=True),
                                     _line(train, ("clip_fraction",), "part des pas coupés")],
                                    "Norme du gradient (avant clipping) et clipping", "norme / fraction", x_label,
                                    hlines=[(1.0, "seuil de clipping")]))
        groups = sorted({g for e in train for g in (e.get("update_ratio") or {})})
        if groups:
            save("update_ratio", line_chart([_line(train, ("update_ratio", g), g) for g in groups],
                                            "Ratio mise à jour / poids, par pas", "‖Δw‖ / ‖w‖", x_label, log_y=True,
                                            hlines=[(1e-4, "1e-4"), (1e-2, "1e-2")]))

    # Temps
    if its:
        phases = [("selfplay", "self-play", "#2563eb"), ("train", "entraînement", "#16a34a"),
                  ("gate", "gating", "#ea580c"), ("eval", "évaluation", "#9333ea"), ("elite", "étalon Elite", "#6b7280")]
        save("time", stacked_bar_chart([it["step"] for it in its],
                                       [{"name": name, "color": color,
                                         "values": [(_get(it, "seconds", k) or 0) / 60 for it in its]}
                                        for k, name, color in phases],
                                       "Temps par itération", "minutes", x_label))

    # Elo final
    elos = _final_elos(events)
    if elos:
        labels = [{"start": "modèle de départ", "best": "rl_best"}[r] for r in elos]
        save("elo", bar_chart(labels, [elos[r].get("elo") for r in elos], "Elo contre Stockfish", "Elo",
                              errors=[elos[r].get("margin") for r in elos], value_fmt="{:.0f}"))
    return charts


def _final_elos(events) -> dict:
    out = {}
    for e in events:
        if e["type"] == "elo" and e.get("role") in ("start", "best"):
            out[e["role"]] = e
    return {r: out[r] for r in ("start", "best") if r in out}


# ============================================================================
# Markdown
# ============================================================================
def _identity(events) -> list:
    launches = [e for e in events if e["type"] == "launch"]
    stops = [e for e in events if e["type"] == "stop"]
    its = [e for e in events if e["type"] == "iteration"]
    first = launches[0] if launches else {}
    args = first.get("args") or {}
    params = first.get("parameters") or {}
    arch = first.get("architecture") or {}
    rl = first.get("rl") or {}
    env = (launches[-1] if launches else {}).get("environment") or {}
    git = (launches[-1] if launches else {}).get("git") or {}
    gating = (f"SPRT [{args.get('gate_elo0')}, {args.get('gate_elo1')}] Elo, α {args.get('gate_alpha')}, "
              f"β {args.get('gate_beta')}, lots de {args.get('gate_batch')}, au plus {args.get('gate_max_games')} parties, "
              f"toutes les {args.get('gate_every')} itération(s)") if args.get("gating") else "non"
    lines = ["| | |", "|---|---|",
             f"| Début / fin | {first.get('time', NA)} → {events[-1].get('time', NA) if events else NA} |",
             f"| Durée (somme des lancements) | {_duration(sum(s.get('seconds') or 0 for s in stops) or None)} |",
             f"| Parties de self-play | {_n(its[-1]['games_done'] if its else 0)} / {_n(launches[-1].get('total_steps') if launches else None)}, "
             f"{_n(len(its))} itérations, {_n(sum(it.get('positions') or 0 for it in its))} positions enregistrées |",
             f"| Modèle | {arch.get('blocks', NA)} blocs × {arch.get('channels', NA)} canaux, {_n(params.get('total'))} paramètres |",
             f"| Départ | {('`' + first['init_from'] + '` (md5 ' + str(first.get('init_from_md5')) + ')') if first.get('init_from') else 'réseau neuf'} |",
             f"| Recherche | {args.get('num_simulations', NA)} simulations pour les coups enregistrés "
             f"({_pct(args.get('full_search_fraction'), 0)} des coups), {args.get('fast_simulations', NA)} pour les autres, "
             f"élagage des cibles {'oui' if args.get('prune_policy') else 'non'}, {rl.get('eval_simulations', NA)} en gating / évaluation |",
             f"| Parties | {args.get('games_per_iteration', NA)} par itération, au plus {args.get('max_steps', NA)} demi-coups, "
             f"abandon {'calibré (seuil max ' + str(args.get('resign_threshold')) + ')' if args.get('resign') else 'non'} |",
             f"| Entraînement | lots {args.get('batch_size', NA)}, lr de départ {rl.get('lr', NA)}"
             f"{', décroissance cosinus jusqu à ' + str(args.get('lr_min_ratio')) + ' × lr' if args.get('lr_decay') else ', constant'}, "
             f"buffer {_n(args.get('buffer_capacity'))} positions, graine {args.get('seed', NA)} |".replace("jusqu à", "jusqu'à"),
             f"| Gating | {gating} |",
             f"| Évaluation | toutes les {args.get('eval_every', NA)} itération(s), {args.get('eval_games', NA)} parties contre "
             f"{args.get('eval_opponent', NA)}{', étalon Elite `' + args['val_data'] + '`' if args.get('val_data') else ''} |",
             f"| Code | commit `{(git.get('commit') or NA)[:12]}`"
             + (f", **{git['uncommitted_changes']} fichier(s) modifié(s) non commité(s)**" if git.get("uncommitted_changes") else "") + " |",
             f"| Matériel | {env.get('gpu', env.get('device', NA))}, torch {env.get('torch', NA)}, CUDA {env.get('cuda', NA)}, Python {env.get('python', NA)} |"]
    if first.get("command"):
        lines.append(f"| Commande | `{first['command']}` |")
    out = ["## Identification", "", *lines, ""]
    if launches:
        out += ["**Lancements**", "", "| # | Début | Parties au départ | Arrêt (parties) | Cause | Durée |", "|---|---|---|---|---|---|"]
        for k, (launch, stop) in enumerate(_launch_pairs(events)):
            out.append(f"| {k + 1} | {launch['time']} | {_n(launch.get('start_step', 0))} | "
                       f"{_n(stop['step']) if stop else NA} | {stop['reason'] if stop else 'inconnue'} | "
                       f"{_duration(stop.get('seconds')) if stop else NA} |")
        out.append("")
    return out


GUIDE = {
    "eval": "La courbe principale : force du modèle évalué (rl_best avec le gating) contre la référence (le modèle de "
            "départ par défaut). Elle doit monter au-dessus de 0, et l'intervalle doit finir par passer au-dessus de 0. "
            "Les traits verts marquent les promotions.",
    "gate": "Chaque point est un gating : Elo du candidat (le réseau entraîné) contre rl_best. Des points durablement "
            "sous 0 : l'entraînement dégrade le modèle au lieu de l'améliorer.",
    "results": "Des nulles ou des parties coupées qui envahissent tout : le self-play ne produit plus de signal (z = 0 "
               "partout). Un fort déséquilibre Blancs / Noirs signale un biais.",
    "length": "Des parties qui s'allongent jusqu'à la limite (max_steps) signalent un jeu sans but ; des parties très "
              "courtes, des abandons trop précoces.",
    "loss_policy": "Les positions neuves n'ont jamais été vues par le réseau : c'est la mesure honnête. La perte ne "
                   "peut pas descendre sous le plancher (entropie des cibles π de la recherche).",
    "loss_value": "La perte sur les positions neuves doit rester sous la référence « toujours 0 ». Si l'écart avec "
                  "l'entraînement grandit, le réseau apprend le buffer par cœur.",
    "search_kl": "Ce que la recherche MCTS corrige dans la policy du réseau. Il baisse quand le réseau apprend ; "
                 "proche de 0, la recherche n'apporte plus rien (plus de simulations, ou cibles trop proches de la policy).",
    "value_r2": "Au-dessus de 0, la value prédit les résultats mieux qu'une constante. L'étalon Elite vérifie qu'elle "
                "reste juste sur des parties humaines réelles.",
    "elite": "Une légère baisse est normale : le réseau joue de plus en plus ses propres coups. Une chute forte "
             "signale un oubli de ce qu'il savait.",
    "lr": "Décroissance en cosinus sur les parties du lancement.",
    "grad": "Des pics isolés sont normaux ; une norme qui grimpe durablement signale une instabilité. Un clipping "
            "élevé et durable (> 50 %) signale un lr trop fort.",
    "update_ratio": "Taille relative d'une mise à jour des poids. Sain : entre 1e-4 et 1e-2. Au-dessus : lr trop fort ; "
                    "en dessous : la partie concernée n'apprend presque plus.",
    "time": "Où part le temps de chaque itération.",
}
TITLES = {"eval": "Progrès contre la référence", "gate": "Gating", "results": "Résultats du self-play",
          "length": "Longueur des parties", "loss_policy": "Perte policy", "loss_value": "Perte value",
          "search_kl": "Apport de la recherche", "value_r2": "Utilité de la value", "elite": "Étalon Elite",
          "lr": "Taux d'apprentissage", "grad": "Gradient et clipping", "update_ratio": "Taille des mises à jour",
          "time": "Temps par phase"}


def _elo_section(events, charts) -> list:
    md = ["## Elo contre Stockfish", ""]
    elos = _final_elos(events)
    if not elos:
        return md + ["Non mesuré (run interrompue, ou `--no-strength_eval`).", ""]
    names = {"start": "Modèle de départ", "best": "rl_best (fin du RL)"}
    md += ["| Modèle | Elo (95 %) | Simulations | " + " | ".join(
        f"Stockfish {lv}" for lv in next(iter(elos.values())).get("tally", {})) + " |"]
    md.append("|---|---|---|" + "---|" * len(next(iter(elos.values())).get("tally", {})))
    for role, e in elos.items():
        if e.get("error"):
            md.append(f"| {names[role]} | non mesuré : {e['error']} | | |")
            continue
        cells = [f"{w} V / {d} N / {lo} D ({_pct((w + 0.5 * d) / max(1, w + d + lo), 0)})"
                 for w, d, lo in e.get("tally", {}).values()]
        same = " (identique : aucune promotion)" if e.get("same_as_start") else ""
        md.append(f"| {names[role]}{same} `{e.get('model')}` | **{_num(e.get('elo'), '{:.0f}')} ± {_num(e.get('margin'), '{:.0f}')}** | "
                  f"{e.get('num_simulations', NA)} | " + " | ".join(cells) + " |")
    md.append("")
    s, b = elos.get("start"), elos.get("best")
    if s and b and s.get("elo") is not None and b.get("elo") is not None:
        diff = b["elo"] - s["elo"]
        sig = abs(diff) > (s.get("margin") or 0) + (b.get("margin") or 0)
        md += [f"**Écart dû au RL : {diff:+.0f} Elo** "
               + ("(significatif : les intervalles sont disjoints)." if sig else "(non significatif : les intervalles se chevauchent)."), ""]
    if "elo" in charts:
        md += [f"![Elo]({charts['elo']})", ""]
    e = next(iter(elos.values()))
    md += [f"Mêmes réglages pour les deux mesures : {e.get('engine', NA)} à {e.get('movetime', NA)} s par coup, "
           f"{e.get('games_per_level', NA)} parties par niveau. L'échelle est celle de `UCI_Elo` de Stockfish : elle "
           f"sert à comparer des modèles mesurés avec les mêmes réglages, pas à donner un Elo Lichess ou FIDE.", ""]
    return md


def build_rl_report(report_dir: str, events: list) -> str:
    name = os.path.basename(os.path.normpath(report_dir))
    charts = write_rl_charts(events, os.path.join(report_dir, "charts"))
    rules = rl_verdict_rules(events)
    statuses = [r[0] for r in rules if r[0] != NA]
    overall = BAD if BAD in statuses else WARN if WARN in statuses else OK if statuses else NA
    its = [e for e in events if e["type"] == "iteration"]
    train = {e["step"]: e for e in events if e["type"] == "train"}

    md = [f"# Rapport d'entraînement RL : {name}", "",
          f"> Généré le {time.strftime('%Y-%m-%d %H:%M')} à partir de `metrics.jsonl` "
          f"({len(events)} événements). Valeurs complètes : `report.json`.", "",
          f"## Verdict : {overall}", "", "| | Critère | Valeur | Seuil |", "|---|---|---|---|"]
    md += [f"| {s} | {c} | {v} | {t} |" for s, c, v, t in rules]
    md.append("")

    # Indicateurs clés
    md += ["## Indicateurs clés", ""]
    if its:
        quarter = _last_quarter(its)
        cats = {k: sum(categorize(it.get("results") or {})[k] for it in quarter) for k, _, _ in CATEGORIES}
        games = max(1, sum(cats.values()))
        draws = {}
        for it in quarter:
            for r, c in (it.get("results") or {}).items():
                if r in DRAW_LABELS:
                    draws[DRAW_LABELS[r]] = draws.get(DRAW_LABELS[r], 0) + c
        last_eval = next((it for it in reversed(its) if _ref_eval(it) and not _ref_eval(it).get("skipped")), None)
        last_fresh = next((it["fresh"] for it in reversed(its) if it.get("fresh")), {})
        start_elite = next((e for e in events if e["type"] == "elite" and e.get("role") == "start"), None)
        last_elite = next((e for e in reversed(events) if e["type"] == "elite" and e.get("role") == "final"), None) \
            or next((it["elite"] for it in reversed(its) if it.get("elite")), None)
        md += ["| Mesure | Valeur |", "|---|---|"]
        if last_eval:
            r = last_eval["eval"]["reference"]
            md.append(f"| Dernière évaluation contre la référence (itération {last_eval['step']}) | {r['wins']} V / "
                      f"{r['draws']} N / {r['losses']} D, score {_pct(r['score'])}, "
                      f"**{_num(r.get('elo'), '{:+.0f}')} ± {_num(r.get('margin'), '{:.0f}')} Elo** |")
        md.append(f"| Promotions | {its[-1].get('promotions_total', 0)} |")
        md.append(f"| Self-play, dernier quart ({len(quarter)} itérations) | Blancs {_pct(cats['white'] / games)}, "
                  f"Noirs {_pct(cats['black'] / games)}, abandons {_pct(cats['resign'] / games)}, "
                  f"nulles {_pct(cats['draw'] / games)}, coupées {_pct(cats['max_steps'] / games)} |")
        if draws:
            md.append("| Nulles par motif (dernier quart) | " + ", ".join(f"{k} {v}" for k, v in sorted(draws.items(), key=lambda kv: -kv[1])) + " |")
        md.append(f"| Longueur moyenne des parties (dernier quart) | {_num(_median([it.get('moves_mean') for it in quarter]), '{:.0f}')} demi-coups |")
        md.append(f"| Positions neuves (dernière itération) : R² de la value | {_num(last_fresh.get('value_r2'), '{:.3f}')} |")
        md.append(f"| Apport de la recherche (KL π ‖ policy, dernière itération) | {_num(last_fresh.get('search_kl'), '{:.3f}')} nats |")
        md.append(f"| Réutilisation du buffer (positions tirées / positions neuves) | "
                  f"{_num(_median([it.get('reuse') for it in quarter]), '{:.1f}')} |")
        if start_elite:
            le = last_elite or {}
            md.append(f"| Étalon Elite, départ → fin : top-1 | {_pct(start_elite.get('top1'))} → {_pct(le.get('top1'))} |")
            md.append(f"| Étalon Elite : R² de la value | {_num(start_elite.get('value_r2'), '{:.3f}')} → {_num(le.get('value_r2'), '{:.3f}')} |")
            md.append(f"| Étalon Elite : coups illégaux, symétrie | {_pct(start_elite.get('illegal_mass'), 2)} → "
                      f"{_pct(le.get('illegal_mass'), 2)} ; {_num(start_elite.get('symmetry'))} → {_num(le.get('symmetry'))} |")
        md.append("")
    else:
        md += ["Aucune itération terminée.", ""]

    md += _elo_section(events, charts)

    # Apprentissage
    md += ["## Apprentissage", ""]
    for key in ("eval", "gate", "results", "length", "loss_policy", "loss_value", "search_kl", "value_r2", "elite",
                "lr", "grad", "update_ratio", "time"):
        if key in charts:
            md += [f"### {TITLES[key]}", "", f"![{TITLES[key]}]({charts[key]})", "", GUIDE[key], ""]
    if its:
        md += ["### Itérations", "",
               "| It. | Parties | Blancs / Noirs / abandons / nulles / coupées | Long. | Pas | P lots | V lots | V neuves | R² neuves | KL | Gating | Éval. réf. | Elite top-1 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for it in its:
            c = categorize(it.get("results") or {})
            t = train.get(it["step"]) or {}
            g = it.get("gate")
            gate = NA if not g else f"{_num(g.get('elo'), '{:+.0f}')} ({g['games']} p.){' **promu**' if g.get('promoted') else ''}"
            r = _ref_eval(it)
            ref = NA if not r else "ignorée" if r.get("skipped") else f"{_num(r.get('elo'), '{:+.0f}')} ± {_num(r.get('margin'), '{:.0f}')}"
            md.append(f"| {it['step']} | {_n(it.get('games_done'))} | {c['white']} / {c['black']} / {c['resign']} / {c['draw']} / {c['max_steps']} | "
                      f"{_num(it.get('moves_mean'), '{:.0f}')} | {it.get('train_steps', 0)} | {_num(t.get('policy_loss'), '{:.3f}')} | "
                      f"{_num(t.get('value_loss'), '{:.3f}')} | {_num(_get(it, 'fresh', 'value_mse'), '{:.3f}')} | "
                      f"{_num(_get(it, 'fresh', 'value_r2'), '{:.3f}')} | {_num(_get(it, 'fresh', 'search_kl'), '{:.3f}')} | "
                      f"{gate} | {ref} | {_pct(_get(it, 'elite', 'top1'))} |")
        md.append("")

    md += _identity(events)
    path = os.path.join(report_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(report_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(_clean({"name": name, "kind": "rl", "verdict": overall,
                          "rules": [{"status": s, "criterion": c, "value": v, "threshold": t} for s, c, v, t in rules],
                          "events": events}), f, indent=1, ensure_ascii=False)
    return path
