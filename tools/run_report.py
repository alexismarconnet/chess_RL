"""
Rapport de fin d'entraînement : reports/<nom>/report.md (tableau de bord), report.json, charts/*.svg.
Supervisé : ce module. RL (train.py) : tools/rl_report.py, choisi d'après le champ "kind" du lancement.

Appelé automatiquement à la fin de train_supervised.py --data_dir et de train.py. Utilisable aussi après coup, par exemple pour
une run lancée avec un ancien code (les courbes se limitent alors aux colonnes de son CSV) :

  python -m tools.run_report --model saved_models/supervised_elite.pt --data_dir data/shards/elite_v2 \
      --csv logs/supervised_20261204_132019.csv --elo
  python -m tools.run_report --rebuild reports/supervised_elite      # régénère seulement le rapport
"""
import argparse
import csv
import json
import math
import os
import statistics
import time
import torch
from tools.svg_charts import bar_chart, line_chart
from training.run_metrics import _clean, environment_info, file_md5, git_info, read_events

ELO_LEVELS = (1320, 1500, 1700)
ELO_GAMES = 100
ELO_SIMULATIONS = 200
ELO_MOVETIME = 0.1
SYMMETRY_POSITIONS = 5000

OK, WARN, BAD, NA = "✅", "⚠️", "❌", "—"


# ============================================================================
# Évaluation finale (validation complète + Elo)
# ============================================================================
def _load_net(path, device):
    from models import ChessNet, infer_arch, read_state_dict
    sd = read_state_dict(path, device="cpu")
    net = ChessNet(**infer_arch(sd))
    net.load_state_dict(sd)
    return net.to(device).eval()


def previous_elo(csv_path: str):
    """Dernière ligne de logs/elo_results.csv (avant la mesure de cette run), ou None."""
    if not csv_path or not os.path.exists(csv_path):
        return None
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("elo")]
    if not rows:
        return None
    r = rows[-1]
    return {"date": r["date"], "model": r["model"], "elo": float(r["elo"]),
            "margin": float(r["margin95"]) if r.get("margin95") else None,
            "num_simulations": r.get("num_simulations"), "games_per_level": r.get("games_per_level")}


def final_evaluation(recorder_log, data_dir: str, models: dict, device, amp: bool, batch_size: int = 1024,
                     elo: bool = True, elo_levels=ELO_LEVELS, elo_games: int = ELO_GAMES,
                     elo_simulations: int = ELO_SIMULATIONS, elo_movetime: float = ELO_MOVETIME,
                     elo_csv: str = "logs/elo_results.csv", workers=None, seed: int = 0):
    """
    `models` : {"final": chemin, "best": chemin ou None}. Valide chaque modèle sur TOUTE la validation, mesure la
    symétrie, puis l'Elo du meilleur des deux (plus faible perte P + V). `recorder_log(type, **champs)` écrit les
    événements "final" et "elo". Renvoie le chemin du modèle retenu.
    """
    from training.evaluation import evaluate_positions, fixed_subset, legal_actions, symmetry
    from training.shards import load_shard
    device = torch.device(device)
    t0 = time.monotonic()
    val = load_shard(data_dir, "val", mmap=False)
    print(f"Évaluation finale : {len(val[0]):,} positions de validation (coups légaux en cours de calcul)...".replace(",", " "))
    legal = legal_actions(val[0], workers=workers)
    sym = fixed_subset(val, SYMMETRY_POSITIONS, seed=1)[0]
    results, seen = {}, {}
    for role, path in models.items():
        if not path or not os.path.exists(path):
            continue
        md5 = file_md5(path)
        if md5 in seen:                      # meilleur == final : pas de double calcul
            results[role] = dict(results[seen[md5]], path=path)
            continue
        net = _load_net(path, device)
        res = evaluate_positions(net, *val, legal, device, batch_size=batch_size, amp=amp)
        res.update(path=path, md5=md5, symmetry=symmetry(net, sym, device, batch_size, amp))
        results[role] = res
        seen[md5] = role
        print(f"  {role:5s} : P {res['policy_loss']:.4f} top-1 {res['top1']:.3f} top-3 {res['top3']:.3f} | "
              f"V {res['value_mse']:.4f} (réf. 0 : {res['value_mse_zero']:.4f}, R² {res['value_r2']:.3f}) | "
              f"illégal {res['illegal_mass']:.4f} | symétrie {res['symmetry']['value_gap_mean']:.4f}")
        del net
    chosen = min(results, key=lambda r: results[r]["policy_loss"] + results[r]["value_mse"])
    recorder_log("final", models=results, chosen=chosen, seconds=time.monotonic() - t0)
    chosen_path = results[chosen]["path"]

    if elo:
        recorder_log("elo", **measure_final_elo(chosen_path, elo_levels, elo_games, elo_simulations, elo_movetime,
                                                elo_csv, seed))
    return chosen_path


def final_rl_elo(recorder_log, start_model, final_model, same: bool = False, seed: int = 0, **elo_settings):
    """
    RL : Elo du modèle de départ puis du modèle final (rl_best), l'un après l'autre avec les mêmes réglages.
    `same` : aucun changement depuis le départ (aucune promotion) : une seule mesure, recopiée pour les deux.
    Écrit deux événements "elo" (role "start" / "best").
    """
    settings = dict(levels=ELO_LEVELS, games=ELO_GAMES, simulations=ELO_SIMULATIONS, movetime=ELO_MOVETIME,
                    csv_path="logs/elo_results.csv")
    settings.update(elo_settings)
    start = None
    if start_model:
        print("Elo du modèle de départ :")
        start = measure_final_elo(start_model, seed=seed, **settings)
        recorder_log("elo", role="start", **start)
    if same and start is not None:
        recorder_log("elo", role="best", same_as_start=True, **dict(start, model=final_model))
    else:
        print("Elo du modèle final (rl_best) :")
        recorder_log("elo", role="best", **measure_final_elo(final_model, seed=seed, **settings))


def measure_final_elo(model_path, levels, games, simulations, movetime, csv_path, seed=0) -> dict:
    from agent import MCTSAgent
    from engine.uci import engine_info
    from evaluate_elo import find_stockfish, measure_elo
    t0 = time.monotonic()
    before = previous_elo(csv_path)
    engine_path = find_stockfish()
    if engine_path is None:
        print("Elo non mesuré : Stockfish introuvable (voir evaluate_elo.py pour l'installer).")
        return {"error": "Stockfish introuvable", "model": model_path, "previous": before}
    name, min_elo, max_elo = engine_info(engine_path)
    levels = [lv for lv in levels if min_elo is not None and min_elo <= lv <= max_elo]
    if not levels:
        return {"error": f"{name} : niveaux hors plage ou UCI_Elo absent", "model": model_path, "previous": before}
    agent = MCTSAgent(num_simulations=simulations, temperature=0.0)
    agent.load(model_path)
    print(f"Elo : {model_path} contre {name}, niveaux {levels}, {games} parties par niveau, {simulations} simulations")
    res = measure_elo(agent, model_path, engine_path, name, levels, games, movetime, seed=seed, csv_path=csv_path)
    res["tally"] = {str(k): list(v) for k, v in res["tally"].items()}
    res.update(model=model_path, previous=before, seconds=time.monotonic() - t0)
    if res["elo"] is not None:
        print(f"Elo estimé : {res['elo']:.0f} ± {res['margin']:.0f} (95 %)")
    return res


# ============================================================================
# Construction du rapport
# ============================================================================
def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def _num(v, fmt="{:.4f}"):
    return NA if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt.format(v)


def _pct(v, digits=1):
    return NA if v is None else f"{100 * v:.{digits}f} %"


def _duration(seconds):
    if seconds is None:
        return NA
    h, rem = divmod(int(seconds), 3600)
    return f"{h} h {rem // 60:02d} min" if h else f"{rem // 60} min {rem % 60:02d} s"


def verdict_rules(events) -> list:
    """[(statut, critère, valeur, seuil)] : règles explicites, toutes affichées dans le rapport."""
    train = [e for e in events if e["type"] == "train"]
    vals = [e for e in events if e["type"] == "val" and _get(e, "val", "policy_loss") is not None]
    final = next((e for e in reversed(events) if e["type"] == "final"), None)
    chosen = _get(final, "models", final["chosen"]) if final else None
    last_val = _get(vals[-1], "val") if vals else None
    rules = []

    # 1. Stabilité numérique
    bad = [e for e in train if e.get("policy_loss") is None or e.get("value_loss") is None]
    steps = sum(e.get("steps") or 0 for e in train)
    skipped = sum(e.get("skipped_steps") or 0 for e in train)
    if not train:
        rules.append((NA, "Pas de nan, pas sautés fp16 < 1 %", "pas de courbes", "—"))
    else:
        status = BAD if bad or (steps and skipped / steps > 0.01) else OK
        rules.append((status, "Pas de nan, pas sautés fp16 < 1 %",
                      f"{len(bad)} intervalle(s) nan, {skipped} pas sautés / {steps}", "0 nan, < 1 %"))

    # 2. La validation baisse encore sur le dernier quart de la run
    if len(vals) >= 2:
        last = vals[-1]
        ref = [e for e in vals if e["step"] <= 0.75 * last["step"]]
        ref = ref[-1] if ref else vals[0]
        total = lambda e: e["val"]["policy_loss"] + e["val"].get("value_mse", e["val"].get("value_loss", 0))  # noqa: E731
        d = total(last) - total(ref)
        rules.append((OK if d < 0 else WARN, "Perte de validation (P + V) en baisse sur le dernier quart",
                      f"{total(ref):.4f} (pas {ref['step']:,}) → {total(last):.4f} (pas {last['step']:,})".replace(",", " "),
                      "en baisse"))
    else:
        rules.append((NA, "Perte de validation (P + V) en baisse sur le dernier quart", "moins de 2 validations", "en baisse"))

    # 3. Taille des mises à jour (lr adapté)
    half = [e for e in train[len(train) // 2:] if e.get("update_ratio")]
    if half:
        med = {g: statistics.median(e["update_ratio"][g] for e in half if e["update_ratio"].get(g) is not None)
               for g in half[-1]["update_ratio"]}
        out = [g for g, v in med.items() if not 1e-4 <= v <= 1e-2]
        rules.append((WARN if out else OK, "Ratio mise à jour / poids par pas (2e moitié, médiane)",
                      ", ".join(f"{g} {v:.1e}" for g, v in med.items()), "entre 1e-4 et 1e-2"))
    else:
        rules.append((NA, "Ratio mise à jour / poids par pas (2e moitié, médiane)", "non mesuré", "entre 1e-4 et 1e-2"))

    # 4. Sur-apprentissage
    if vals:
        flagged = any(e.get("overfitting") for e in vals[-2:])
        gap = None
        if _get(vals[-1], "train_subset", "value_mse") is not None:
            gap = vals[-1]["val"]["value_mse"] - vals[-1]["train_subset"]["value_mse"]
        rules.append((WARN if flagged else OK, "Pas de sur-apprentissage de la value",
                      ("alerte levée" if flagged else "aucune alerte") + (f", écart V val − train {gap:+.4f}" if gap is not None else ""),
                      "pas d'alerte"))
    else:
        rules.append((NA, "Pas de sur-apprentissage de la value", "pas de validation", "pas d'alerte"))

    ref_metrics = chosen or last_val or {}
    # 5. Utilité de la value
    r2 = ref_metrics.get("value_r2")
    rules.append(((NA if r2 is None else OK if r2 > 0.1 else WARN if r2 > 0 else BAD),
                  "La value fait mieux que « toujours 0 » (R²)", _num(r2, "{:.3f}"), "> 0,1"))
    # 6. Règles du jeu
    ill = ref_metrics.get("illegal_mass")
    rules.append(((NA if ill is None else OK if ill < 0.01 else WARN), "Probabilité donnée aux coups illégaux",
                  _pct(ill, 2), "< 1 %"))
    # 7. Symétrie
    sym = _get(ref_metrics, "symmetry", "value_gap_mean")
    if sym is None and vals:
        sym = _get(vals[-1], "symmetry", "value_gap_mean")
    rules.append(((NA if sym is None else OK if sym < 0.05 else WARN), "Symétrie Blancs/Noirs (écart moyen de value)",
                  _num(sym), "< 0,05"))
    return rules


def _series(events, kind, path, name, dashed=False):
    xs, ys = [], []
    for e in events:
        if e["type"] == kind:
            xs.append(e.get("step"))
            ys.append(_get(e, *path))
    return {"name": name, "x": xs, "y": ys, "dashed": dashed}


def write_charts(events, chart_dir) -> dict:
    """Écrit les SVG ; renvoie {clé: nom de fichier} des graphiques produits."""
    os.makedirs(chart_dir, exist_ok=True)
    charts = {}

    def save(key, svg):
        with open(os.path.join(chart_dir, f"{key}.svg"), "w", encoding="utf-8") as f:
            f.write(svg)
        charts[key] = f"charts/{key}.svg"

    vals = [e for e in events if e["type"] == "val"]
    zero = [_get(e, "val", "value_mse_zero") for e in vals if _get(e, "val", "value_mse_zero") is not None]
    save("loss_policy", line_chart([
        _series(events, "train", ["policy_loss"], "entraînement (lots)"),
        _series(events, "val", ["val", "policy_loss"], "validation"),
        _series(events, "val", ["train_subset", "policy_loss"], "positions d'entraînement fixes", dashed=True),
    ], "Perte policy (P)", "entropie croisée"))
    save("loss_value", line_chart([
        _series(events, "train", ["value_loss"], "entraînement (lots)"),
        _series(events, "val", ["val", "value_mse"], "validation"),
        _series(events, "val", ["train_subset", "value_mse"], "positions d'entraînement fixes", dashed=True),
    ], "Perte value (V)", "MSE", hlines=[(statistics.mean(zero), "référence « toujours 0 »")] if zero else ()))
    acc = [_series(events, "val", ["val", "top1"], "top-1 validation"),
           _series(events, "val", ["val", "top3"], "top-3 validation"),
           _series(events, "val", ["train_subset", "top1"], "top-1 entraînement fixe", dashed=True)]
    if not any(v is not None for v in acc[0]["y"]):
        acc = [_series(events, "val", ["val", "top1_raw"], "top-1 validation (toutes actions)")]
    save("accuracy", line_chart(acc, "Précision de la policy", "part des positions"))
    save("lr", line_chart([_series(events, "train", ["lr"], "lr")], "Taux d'apprentissage", "lr"))
    if any(e.get("grad_norm_mean") is not None for e in events if e["type"] == "train"):
        save("grad", line_chart([_series(events, "train", ["grad_norm_mean"], "moyenne"),
                                 _series(events, "train", ["grad_norm_max"], "maximum", dashed=True)],
                                "Norme du gradient (avant clipping)", "norme", hlines=[(1.0, "seuil de clipping")]))
        save("clip", line_chart([_series(events, "train", ["clip_fraction"], "pas coupés")],
                                "Part des pas où le clipping coupe le gradient", "fraction"))
        groups = sorted({g for e in events if e["type"] == "train" for g in (e.get("update_ratio") or {})})
        if groups:
            save("update_ratio", line_chart([_series(events, "train", ["update_ratio", g], g) for g in groups],
                                            "Ratio mise à jour / poids, par pas", "‖Δw‖ / ‖w‖", log_y=True,
                                            hlines=[(1e-4, "1e-4"), (1e-2, "1e-2")]))
    if any(_get(e, "symmetry", "value_gap_mean") is not None for e in vals):
        save("symmetry", line_chart([_series(events, "val", ["symmetry", "value_gap_mean"], "écart moyen"),
                                     _series(events, "val", ["symmetry", "value_gap_max"], "écart maximal", dashed=True)],
                                    "Symétrie Blancs/Noirs : écart de value avec la position miroir", "|Δv|",
                                    hlines=[(0.05, "seuil 0,05")]))
    elo = next((e for e in reversed(events) if e["type"] == "elo" and e.get("tally")), None)
    if elo:
        labels, scores = [], []
        for lv, (w, d, l) in elo["tally"].items():
            labels.append(f"Stockfish {lv}")
            scores.append(100 * (w + 0.5 * d) / max(1, w + d + l))
        save("elo", bar_chart(labels, scores, "Score contre Stockfish par niveau", "score (%)",
                              hlines=[(50, "50 % = même force")], value_fmt="{:.0f} %"))
    return charts


def _n(v) -> str:
    """Entier avec espaces comme séparateurs de milliers."""
    return NA if v is None else f"{int(v):,}".replace(",", " ")


def _launch_pairs(events):
    """[(lancement, arrêt ou None)] : chaque arrêt appartient au dernier lancement qui le précède dans le journal."""
    pairs = []
    for e in events:
        if e["type"] == "launch":
            pairs.append([e, None])
        elif e["type"] == "stop" and pairs and pairs[-1][1] is None:
            pairs[-1][1] = e
    return pairs


def _identity_section(events) -> list:
    launches = [e for e in events if e["type"] == "launch"]
    stops = [e for e in events if e["type"] == "stop"]
    first = launches[0] if launches else {}
    args = first.get("args") or {}
    data = first.get("data") or {}
    params = first.get("parameters") or {}
    env = (launches[-1] if launches else {}).get("environment") or {}
    git = (launches[-1] if launches else {}).get("git") or {}
    train = [e for e in events if e["type"] == "train"]
    last_step = max([e.get("step") or 0 for e in events if e.get("step") is not None] or [0])
    seen = last_step * (args.get("batch_size") or 0)
    passes = f"{seen / data['train_positions']:.2f}" if data.get("train_positions") and seen else NA
    lines = ["| | |", "|---|---|",
             f"| Début / fin | {first.get('time', NA)} → {events[-1].get('time', NA) if events else NA} |",
             f"| Durée d'entraînement (somme des lancements) | {_duration(sum(s.get('seconds') or 0 for s in stops) or None)} |",
             f"| Pas | {last_step:,} / {first.get('total_steps') or NA} |".replace(",", " "),
             f"| Données | `{args.get('data_dir', NA)}` : {_n(data.get('train_positions'))} positions d'entraînement "
             f"({_n(data.get('games'))} parties), {_n(data.get('val_positions'))} de validation |",
             f"| Passes sur les données (positions vues / positions d'entraînement) | {passes} |",
             f"| Modèle | {(first.get('architecture') or {}).get('blocks', NA)} blocs × {(first.get('architecture') or {}).get('channels', NA)} canaux, "
             f"{_n(params.get('total'))} paramètres (tronc {_n(params.get('trunk'))}, policy {_n(params.get('policy'))}, "
             f"value {_n(params.get('value'))}) |",
             f"| Départ | {('`' + first['init_from'] + '` (md5 ' + str(first.get('init_from_md5')) + ')') if first.get('init_from') else 'réseau neuf'} |",
             f"| Réglages | lots {args.get('batch_size', NA)}, lr max {args.get('lr', NA)}, warmup {args.get('warmup_steps', NA)} pas, "
             f"{args.get('epochs', NA)} époque(s), graine {args.get('seed', NA)}, fp16 {args.get('fp16', NA)} |",
             f"| Code | commit `{(git.get('commit') or NA)[:12]}`"
             + (f", **{git['uncommitted_changes']} fichier(s) modifié(s) non commité(s)**" if git.get("uncommitted_changes") else "") + " |",
             f"| Matériel | {env.get('gpu', env.get('device', NA))}, torch {env.get('torch', NA)}, CUDA {env.get('cuda', NA)}, Python {env.get('python', NA)} |"]
    if first.get("command"):
        lines.append(f"| Commande | `{first['command']}` |")
    if first.get("posthoc"):
        lines.append("| Remarque | Run lancée avec un ancien code : courbes limitées aux colonnes de son CSV |")
    out = ["## Identification", "", *lines, ""]
    if launches:
        out += ["**Lancements**", "", "| # | Début | Pas de départ | Arrêt | Cause | Durée |", "|---|---|---|---|---|---|"]
        for k, (launch, stop) in enumerate(_launch_pairs(events)):
            out.append(f"| {k + 1} | {launch['time']} | {launch.get('start_step', 0):,} | "
                       f"{(f'{stop['step']:,}' if stop else NA)} | {stop['reason'] if stop else 'inconnue'} | "
                       f"{_duration(stop.get('seconds')) if stop else NA} |".replace(",", " "))
        out.append("")
    if train:
        speeds = [e["positions_per_s"] for e in train if e.get("positions_per_s")]
        if speeds:
            out += [f"Vitesse médiane : {statistics.median(speeds):,.0f} positions/s.".replace(",", " "), ""]
    return out


def build_report(report_dir: str) -> str:
    """Construit report.md, report.json et charts/ à partir de metrics.jsonl ; renvoie le chemin de report.md."""
    events = read_events(os.path.join(report_dir, "metrics.jsonl"))
    if next((e for e in events if e["type"] == "launch"), {}).get("kind") == "rl":
        from tools.rl_report import build_rl_report
        return build_rl_report(report_dir, events)
    name = os.path.basename(os.path.normpath(report_dir))
    charts = write_charts(events, os.path.join(report_dir, "charts"))
    rules = verdict_rules(events)
    statuses = [r[0] for r in rules if r[0] != NA]
    overall = BAD if BAD in statuses else WARN if WARN in statuses else OK if statuses else NA
    final = next((e for e in reversed(events) if e["type"] == "final"), None)
    elo = next((e for e in reversed(events) if e["type"] == "elo"), None)
    vals = [e for e in events if e["type"] == "val"]

    md = [f"# Rapport d'entraînement : {name}", "",
          f"> Généré le {time.strftime('%Y-%m-%d %H:%M')} à partir de `metrics.jsonl` "
          f"({len(events)} événements). Valeurs complètes : `report.json`.", "",
          f"## Verdict : {overall}", "", "| | Critère | Valeur | Seuil |", "|---|---|---|---|"]
    md += [f"| {s} | {c} | {v} | {t} |" for s, c, v, t in rules]
    md.append("")

    # Indicateurs clés
    md += ["## Indicateurs clés", ""]
    if final:
        cols = [r for r in ("final", "best") if r in final["models"]]
        head = {"final": "Modèle final", "best": "Meilleur (`_best.pt`)"}
        md += ["Mesurés sur **toute** la validation (" + f"{final['models'][cols[0]]['n']:,}".replace(",", " ")
               + " positions, parties jamais vues). " + f"Modèle retenu pour l'Elo : **{head[final['chosen']]}**.", "",
               "| Mesure | " + " | ".join(head[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        rows = [("Perte P (entropie croisée)", "policy_loss", "{:.4f}"), ("Perplexité (« hésite entre N coups »)", "perplexity", "{:.2f}"),
                ("Précision top-1 (coups légaux)", "top1", "pct"), ("Précision top-3", "top3", "pct"),
                ("Probabilité sur coups illégaux", "illegal_mass", "pct2"), ("Perte V (MSE)", "value_mse", "{:.4f}"),
                ("Référence « toujours 0 »", "value_mse_zero", "{:.4f}"), ("R² de la value", "value_r2", "{:.3f}")]
        for label, key, fmt in rows:
            cells = []
            for c in cols:
                v = final["models"][c].get(key)
                cells.append(_pct(v) if fmt == "pct" else _pct(v, 2) if fmt == "pct2" else _num(v, fmt))
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("| Symétrie (écart moyen de value) | " + " | ".join(
            _num(_get(final["models"][c], "symmetry", "value_gap_mean")) for c in cols) + " |")
        md.append("")
    elif vals:
        last = vals[-1]
        md += [f"Pas d'évaluation finale (run interrompue) : dernière validation, pas {last['step']:,}.".replace(",", " "), "",
               "| Mesure | Valeur |", "|---|---|",
               f"| Perte P | {_num(_get(last, 'val', 'policy_loss'))} |",
               f"| Précision top-1 | {_pct(_get(last, 'val', 'top1') or _get(last, 'val', 'top1_raw'))} |",
               f"| Perte V | {_num(_get(last, 'val', 'value_mse'))} |",
               f"| R² de la value | {_num(_get(last, 'val', 'value_r2'), '{:.3f}')} |", ""]
    best_val = next((e for e in reversed(vals) if e.get("best")), None)
    if best_val:
        md += [f"Meilleure validation périodique au pas {best_val['step']:,} (écrite dans `_best.pt`).".replace(",", " "), ""]

    # Elo
    md += ["## Elo contre Stockfish", ""]
    if elo and elo.get("tally"):
        md += [f"**{_num(elo['elo'], '{:.0f}')} ± {_num(elo['margin'], '{:.0f}')}** (95 %), modèle `{elo['model']}`, "
               f"{elo['num_simulations']} simulations par coup, {elo['engine']} à {elo['movetime']} s par coup, "
               f"{elo['games_per_level']} parties par niveau.", ""]
        prev = elo.get("previous")
        if prev:
            md += [f"Mesure précédente ({prev['date']}, `{prev['model']}`) : {prev['elo']:.0f}"
                   + (f" ± {prev['margin']:.0f}" if prev.get("margin") else "")
                   + (f", soit **{elo['elo'] - prev['elo']:+.0f} Elo**" if elo.get("elo") is not None else "") + ".", ""]
        md += ["| Niveau | Victoires | Nulles | Défaites | Score |", "|---|---|---|---|---|"]
        for lv, (w, d, l) in elo["tally"].items():
            md.append(f"| {lv} | {w} | {d} | {l} | {_pct((w + 0.5 * d) / max(1, w + d + l))} |")
        md += ["", f"![Elo]({charts['elo']})" if "elo" in charts else "", "",
               "L'échelle est celle de `UCI_Elo` de Stockfish (classement entre moteurs, ±100 environ), "
               "pas un Elo Lichess ou FIDE : elle sert à comparer des modèles mesurés avec les mêmes réglages.", ""]
    elif elo:
        md += [f"Non mesuré : {elo.get('error')}.", ""]
    else:
        md += ["Non mesuré (run interrompue, ou `--no-strength_eval`).", ""]

    # Apprentissage
    md += ["## Apprentissage", ""]
    guide = {
        "loss_policy": "Les trois courbes doivent baisser. L'écart entre « positions d'entraînement fixes » et "
                       "« validation » mesure le sur-apprentissage : il doit rester petit.",
        "loss_value": "La validation doit passer nettement sous la référence « toujours 0 » ; si elle remonte "
                      "pendant que l'entraînement baisse, la value apprend les parties par cœur.",
        "accuracy": "Part des positions où le modèle joue le coup du joueur Elite (top-1) ou le place dans ses 3 "
                    "premiers choix (top-3).",
        "lr": "Montée (warmup) puis décroissance en cosinus.",
        "grad": "Des pics isolés sont normaux ; une norme qui grimpe durablement signale une instabilité.",
        "clip": "Une part élevée et durable (> 50 %) signale un lr trop fort.",
        "update_ratio": "Taille relative d'une mise à jour des poids. Sain : entre 1e-4 et 1e-2. Au-dessus : lr "
                        "trop fort ; en dessous : la partie concernée n'apprend presque plus.",
        "symmetry": "Écart de value entre une position et la même vue de l'autre camp. Doit rester proche de 0.",
    }
    titles = {"loss_policy": "Perte policy", "loss_value": "Perte value", "accuracy": "Précision", "lr": "Taux d'apprentissage",
              "grad": "Norme du gradient", "clip": "Clipping", "update_ratio": "Taille des mises à jour",
              "symmetry": "Symétrie Blancs/Noirs"}
    for key in ("loss_policy", "loss_value", "accuracy", "lr", "grad", "clip", "update_ratio", "symmetry"):
        if key in charts:
            md += [f"### {titles[key]}", "", f"![{titles[key]}]({charts[key]})", "", guide[key], ""]
    if vals:
        md += ["### Validations périodiques", "",
               "| Pas | Époque | P val | P train fixe | top-1 | top-3 | V val | V train fixe | R² | Illégal | Symétrie | |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in vals:
            v, t = e.get("val") or {}, e.get("train_subset") or {}
            notes = ("meilleur" if e.get("best") else "") + (" ⚠️ sur-apprentissage" if e.get("overfitting") else "")
            md.append(f"| {e['step']:,} | {e.get('epoch', NA)} | {_num(v.get('policy_loss'))} | {_num(t.get('policy_loss'))} | "
                      f"{_pct(v.get('top1') or v.get('top1_raw'))} | {_pct(v.get('top3'))} | {_num(v.get('value_mse'))} | "
                      f"{_num(t.get('value_mse'))} | {_num(v.get('value_r2'), '{:.3f}')} | {_pct(v.get('illegal_mass'), 2)} | "
                      f"{_num(_get(e, 'symmetry', 'value_gap_mean'))} | {notes} |".replace(",", " "))
        md.append("")

    md += _identity_section(events)
    path = os.path.join(report_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(report_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(_clean({"name": name, "verdict": overall,
                          "rules": [{"status": s, "criterion": c, "value": v, "threshold": t} for s, c, v, t in rules],
                          "events": events}), f, indent=1, ensure_ascii=False)
    return path


# ============================================================================
# Utilisation après coup (run lancée avec un ancien code)
# ============================================================================
def import_csv(log, csv_path: str):
    """Convertit un CSV de train_supervised (ancien format, 9 colonnes) en événements train / val."""
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            f_ = lambda k: float(row[k]) if row.get(k) not in (None, "", "nan") else None  # noqa: E731
            step = int(row["step"])
            log("train", step=step, epoch=int(row["epoch"]), lr=f_("lr"), policy_loss=f_("train_p"),
                value_loss=f_("train_v"), source="csv")
            log("val", step=step, epoch=int(row["epoch"]), source="csv",
                val={"policy_loss": f_("val_p"), "value_mse": f_("val_v"), "top1_raw": f_("val_acc")})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rapport de fin d'entraînement (Markdown + SVG + JSON).")
    parser.add_argument("--rebuild", type=str, default=None, help="Dossier de rapport à régénérer (sans rien recalculer).")
    parser.add_argument("--model", type=str, default=None, help="Modèle final (.pt). Le meilleur (_best.pt) est pris à côté.")
    parser.add_argument("--data_dir", type=str, default=None, help="Shards (pour la validation complète).")
    parser.add_argument("--csv", type=str, default=None, help="CSV de train_supervised à importer (ancienne run).")
    parser.add_argument("--report_dir", type=str, default="reports", help="Dossier parent des rapports.")
    parser.add_argument("--elo", action="store_true", help="Mesurer aussi l'Elo contre Stockfish (environ 1 h).")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)
    if args.rebuild:
        print(f"Rapport : {build_report(args.rebuild)}")
        return
    if not args.model or not args.data_dir:
        parser.error("--model et --data_dir sont obligatoires (ou --rebuild DOSSIER).")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    name = os.path.splitext(os.path.basename(args.model))[0]
    report_dir = os.path.join(args.report_dir, name)
    metrics = os.path.join(report_dir, "metrics.jsonl")
    os.makedirs(report_dir, exist_ok=True)
    from training.run_metrics import RunRecorder
    rec = RunRecorder.__new__(RunRecorder)            # écriture seule (pas de réseau à suivre)
    rec.path = metrics
    if not os.path.exists(metrics):
        from training.shards import read_meta
        meta = read_meta(args.data_dir)
        rec.log("launch", posthoc=True, args={"data_dir": args.data_dir},
                git=git_info(), environment=environment_info(device),
                data={k: meta.get(k) for k in ("games", "train_positions", "val_positions", "encoding_version")})
        if args.csv:
            import_csv(rec.log, args.csv)
    from train_supervised import best_path_for
    final_evaluation(rec.log, args.data_dir, {"final": args.model, "best": best_path_for(args.model)}, device,
                     amp=device.type == "cuda", elo=args.elo)
    print(f"Rapport : {build_report(report_dir)}")


if __name__ == "__main__":
    main()
