"""Rapport de fin d'entraînement RL : mesures sur positions neuves, enregistrement par itération, rapport, Elo."""
import json
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import torch
import train
from environment.board_encoder import NUM_ACTIONS
from models import ChessNet, save_weights
from tests.test_elo import FAKE_ENGINE
from tests.test_run_report import random_boards, val_shards
from tools.rl_report import categorize, rl_verdict_rules
from tools.run_report import build_report, final_rl_elo
from tools.svg_charts import stacked_bar_chart
from training.evaluation import evaluate_targets, sparse_targets
from training.run_metrics import RunRecorder, read_events
from environment.board_encoder import encode_position


class FixedNet(torch.nn.Module):
    """Réseau factice : renvoie des logits et des valeurs fixés à l'avance, lot après lot."""
    def __init__(self, logits, values):
        super().__init__()
        self.logits, self.values, self.i = logits, values, 0

    def forward(self, states):
        n = len(states)
        out = self.logits[self.i:self.i + n], self.values[self.i:self.i + n, None]
        self.i += n
        return out


def _positions(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for b in random_boards(n, seed)[:n]:
        k = int(rng.integers(1, 6))
        idx = rng.choice(NUM_ACTIONS, k, replace=False)
        probs = rng.random(k).astype(np.float32)
        out.append((encode_position(b)[1], (idx, probs / probs.sum()), float(rng.choice([-1.0, 0.0, 1.0]))))
    return out


# ----------------------------------------------------------------------------
# Mesures sur les positions neuves
# ----------------------------------------------------------------------------
def test_evaluate_targets_matches_hand_computation():
    pos = _positions()
    compact, pi_idx, pi_prob, z = sparse_targets(pos)
    torch.manual_seed(0)
    logits, values = torch.randn(len(pos), NUM_ACTIONS), torch.rand(len(pos)) * 2 - 1
    res = evaluate_targets(FixedNet(logits, values), compact, pi_idx, pi_prob, z, "cpu", batch_size=5)
    dense = torch.zeros(len(pos), NUM_ACTIONS)
    for r, (_, (idx, probs), _) in enumerate(pos):
        dense[r, torch.as_tensor(idx)] = torch.as_tensor(probs)
    ce = -(dense * torch.log_softmax(logits, 1)).sum(1).mean().item()
    h = -(dense * torch.log(dense.clamp_min(1e-12))).sum(1).mean().item()
    zt = torch.as_tensor(z)
    assert abs(res["policy_loss"] - ce) < 1e-4 and abs(res["target_entropy"] - h) < 1e-4
    assert abs(res["search_kl"] - (ce - h)) < 1e-4 and res["search_kl"] > 0
    assert abs(res["value_mse"] - ((values - zt) ** 2).mean().item()) < 1e-5
    assert abs(res["value_mse_zero"] - (zt ** 2).mean().item()) < 1e-6


def test_search_kl_is_zero_when_the_policy_equals_the_search():
    pos = _positions()
    compact, pi_idx, pi_prob, z = sparse_targets(pos)
    logits = torch.full((len(pos), NUM_ACTIONS), -1e4)
    for r, (_, (idx, probs), _) in enumerate(pos):
        logits[r, torch.as_tensor(idx)] = torch.log(torch.as_tensor(probs))
    res = evaluate_targets(FixedNet(logits, torch.as_tensor(z)), compact, pi_idx, pi_prob, z, "cpu")
    assert abs(res["search_kl"]) < 1e-4 and res["value_mse"] < 1e-9 and abs(res["value_r2"] - 1) < 1e-6


def test_categorize_results():
    cats = categorize({"white_win": 3, "black_win_resign": 2, "white_win_resign": 1, "draw_repetition": 4,
                       "max_steps": 5, "black_win": 1, "draw_50moves": 1})
    assert cats == {"white": 3, "black": 1, "resign": 3, "draw": 5, "max_steps": 5}


def test_stacked_bars_are_valid_and_inside_the_frame():
    svg = stacked_bar_chart(list(range(1, 41)), [{"name": "a", "values": [30.0] * 40}, {"name": "b", "values": [70.0] * 40}],
                            "t", "%")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    rects = list(root.iter(ns + "rect"))
    frame = [r for r in rects if r.get("fill") == "none"][0]
    fy, fh = float(frame.get("y")), float(frame.get("height"))
    bars = [r for r in rects if r.get("fill") not in ("none", "#ffffff") and float(r.get("height")) > 12]
    assert len(bars) == 80
    assert all(fy - 0.5 <= float(r.get("y")) and float(r.get("y")) + float(r.get("height")) <= fy + fh + 0.5 for r in bars)
    ET.fromstring(stacked_bar_chart([], [], "vide"))


# ----------------------------------------------------------------------------
# train.py : enregistrement, rapport partiel sur Ctrl+C, reprise
# ----------------------------------------------------------------------------
def rl_args(tmp_path, data, *extra):
    return ["train.py", "--num_games", "6", "--games_per_iteration", "2", "--max_steps", "8", "--batch_size", "8",
            "--num_simulations", "2", "--blocks", "1", "--channels", "8", "--workers", "0", "--no-resign",
            "--full_search_fraction", "1", "--gating", "--gate_batch", "2", "--gate_max_games", "2",
            "--gate_every", "1", "--eval_every", "1", "--eval_games", "2", "--val_data", data,
            "--save_path", str(tmp_path / "rlA.pt"), "--seed", "0", "--no-strength_eval", *extra]


def test_rl_run_writes_report_and_resume_continues_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = val_shards(tmp_path)
    real = train.Trainer.train_step
    first = {}

    def interrupting(self, buffer, *a, **k):
        first.setdefault("size", len(buffer))
        if len(buffer) > first["size"]:        # pendant l'entraînement de l'itération 2
            raise KeyboardInterrupt
        return real(self, buffer, *a, **k)

    monkeypatch.setattr(train.Trainer, "train_step", interrupting)
    monkeypatch.setattr(sys, "argv", rl_args(tmp_path, data))
    train.main()
    report = tmp_path / "reports" / "rlA"
    assert (report / "report.md").exists()                     # rapport partiel dès l'interruption
    monkeypatch.setattr(train.Trainer, "train_step", real)
    monkeypatch.setattr(sys, "argv", rl_args(tmp_path, data, "--resume"))
    train.main()

    events = read_events(str(report / "metrics.jsonl"))
    kinds = [e["type"] for e in events]
    assert kinds.count("launch") == 2 and all(e["kind"] == "rl" for e in events if e["type"] == "launch")
    assert [e["reason"] for e in events if e["type"] == "stop"] == ["interrompu (Ctrl+C)", "terminé"]
    assert kinds.count("elite") == 2                            # départ (une seule fois) + fin
    its = [e for e in events if e["type"] == "iteration"]
    assert [e["step"] for e in its] == [1, 2, 3]                # l'itération 2 interrompue est rejouée ; 6 parties au total
    for it in its:
        assert {"results", "moves_mean", "positions", "fresh", "seconds", "elite"} <= set(it)
        assert sum(it["results"].values()) == it["games"] == 2 and it["fresh"]["n"] == it["positions"]
    trained = [it for it in its if it["train_steps"]]
    assert trained and all("gate" in it and "train" in it["seconds"] for it in trained)
    train_ev = [e for e in events if e["type"] == "train"]
    assert {e["step"] for e in train_ev} == {it["step"] for it in trained}
    assert all(set(e["update_ratio"]) == {"trunk", "policy", "value"} for e in train_ev)

    md = (report / "report.md").read_text(encoding="utf-8")
    for title in ("## Verdict", "## Indicateurs clés", "## Elo contre Stockfish", "## Apprentissage", "## Identification",
                  "### Itérations", "Étalon Elite"):
        assert title in md
    for chart in ("results", "loss_policy", "loss_value", "search_kl", "value_r2", "elite", "time", "gate"):
        assert (report / "charts" / f"{chart}.svg").exists(), chart
    data_json = json.loads((report / "report.json").read_text(encoding="utf-8"))
    assert data_json["kind"] == "rl" and data_json["verdict"] in ("✅", "⚠️", "❌")

    # Nouveau départ (sans --resume) sous le même nom : l'ancien rapport est mis de côté, pas écrasé
    monkeypatch.setattr(sys, "argv", rl_args(tmp_path, data, "--num_games", "2"))
    train.main()
    archived = [p for p in (tmp_path / "reports").iterdir() if p.name.startswith("rlA_")]
    assert len(archived) == 1 and (archived[0] / "metrics.jsonl").exists()
    assert sum(e["type"] == "launch" for e in read_events(str(report / "metrics.jsonl"))) == 1


# ----------------------------------------------------------------------------
# Verdict et Elo final
# ----------------------------------------------------------------------------
def _write(tmp_path, events):
    report = tmp_path / "rl_synth"
    report.mkdir()
    rec = RunRecorder.__new__(RunRecorder)
    rec.path = str(report / "metrics.jsonl")
    for e in events:
        rec.log(e.pop("type"), **e)
    return report


def test_rl_verdict_progress_and_elo_gap(tmp_path):
    events = [{"type": "launch", "kind": "rl", "args": {"gating": True, "resign": True}}]
    for k in range(1, 9):
        events.append({"type": "train", "step": k, "policy_loss": 2.0, "value_loss": 0.5 - 0.01 * k,
                       "update_ratio": {"trunk": 1e-3, "policy": 1e-3, "value": 1e-3}, "skipped_steps": 0})
        events.append({"type": "iteration", "step": k, "games_done": 10 * k, "games": 10,
                       "results": {"white_win": 4, "black_win": 3, "draw_repetition": 3}, "moves_mean": 80,
                       "positions": 100, "train_steps": 5, "false_resign_rate": 0.02,
                       "fresh": {"value_mse": 0.6, "value_r2": 0.2, "search_kl": 0.5, "policy_loss": 2.2},
                       "gate": {"games": 20, "elo": 40, "promoted": k == 4},
                       "eval": {"reference": {"wins": 30, "draws": 20, "losses": 14, "score": 0.625, "games": 64,
                                              "elo": 88.7, "margin": 70.0}},
                       "seconds": {"selfplay": 60, "train": 10}, "promotions_total": int(k >= 4)})
    events += [{"type": "elo", "role": "start", "elo": 1400.0, "margin": 60.0, "model": "s.pt", "num_simulations": 200,
                "tally": {"1320": [50, 20, 30]}, "engine": "Fake", "movetime": 0.1, "games_per_level": 100},
               {"type": "elo", "role": "best", "elo": 1560.0, "margin": 60.0, "model": "b.pt", "num_simulations": 200,
                "tally": {"1320": [70, 20, 10]}, "engine": "Fake", "movetime": 0.1, "games_per_level": 100}]
    report = _write(tmp_path, events)
    rules = {c: s for s, c, _, _ in rl_verdict_rules(read_events(str(report / "metrics.jsonl")))}
    assert rules["Progrès contre la référence (dernière évaluation, Elo à 95 %)"] == "✅"
    assert rules["Au moins une promotion (gating)"] == "✅"
    assert rules["Self-play non dégénéré (dernier quart)"] == "✅"
    assert rules["Faux abandons (parties de contrôle)"] == "✅"
    md = open(build_report(str(report)), encoding="utf-8").read()
    assert "Écart dû au RL : +160 Elo** (significatif" in md and "+89 ± 70 Elo" in md
    assert (report / "charts" / "elo.svg").exists() and (report / "charts" / "eval.svg").exists()


def test_final_rl_elo_measures_start_then_best(tmp_path, monkeypatch):
    import evaluate_elo
    from engine.uci import engine_info
    _, lo, _ = engine_info(FAKE_ENGINE)
    real = evaluate_elo.measure_elo
    monkeypatch.setattr(evaluate_elo, "find_stockfish", lambda: FAKE_ENGINE)
    monkeypatch.setattr(evaluate_elo, "measure_elo", lambda *a, **k: real(*a, **{**k, "workers": 0}))
    torch.manual_seed(0)
    paths = []
    for name in ("start.pt", "best.pt"):
        paths.append(str(tmp_path / name))
        save_weights(ChessNet(num_blocks=1, hidden_dim=8), paths[-1])
    logged = []
    settings = dict(levels=[lo], games=2, simulations=2, movetime=0.01, csv_path=str(tmp_path / "elo.csv"))
    final_rl_elo(lambda t, **f: logged.append((t, f)), paths[0], paths[1], **settings)
    assert [(t, f["role"], f["model"]) for t, f in logged] == [("elo", "start", paths[0]), ("elo", "best", paths[1])]
    assert all(sum(f["tally"][str(lo)]) == 2 for _, f in logged)
    logged.clear()
    final_rl_elo(lambda t, **f: logged.append((t, f)), paths[0], paths[1], same=True, **settings)
    assert [f["role"] for _, f in logged] == ["start", "best"] and logged[1][1]["same_as_start"]


def test_final_elo_skips_random_start_model_after_resume(tmp_path, monkeypatch):
    """Elo final après reprise : pas de mesure du réseau aléatoire d'un run parti de zéro ; ancre mesurée sinon."""
    import tools.run_report as rr
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(rr, "final_rl_elo", lambda log, start, final, **k: calls.append(start))
    torch.manual_seed(0)
    save_weights(ChessNet(num_blocks=1, hidden_dim=8), str(tmp_path / "init.pt"))
    common = ["--games_per_iteration", "2", "--max_steps", "6", "--batch_size", "4", "--num_simulations", "2",
              "--blocks", "1", "--channels", "8", "--workers", "0", "--no-resign", "--full_search_fraction", "1",
              "--eval_every", "0", "--seed", "0"]
    for name, start in (("scratch", []), ("finetune", ["--init_from", str(tmp_path / "init.pt")])):
        save = ["--save_path", str(tmp_path / f"{name}.pt")]
        monkeypatch.setattr(sys, "argv", ["train.py", "--num_games", "2", "--no-strength_eval", *common, *save, *start])
        train.main()
        monkeypatch.setattr(sys, "argv", ["train.py", "--num_games", "4", "--resume", *common, *save])
        train.main()
    assert calls[0] is None                                              # parti de zéro : rien à mesurer au départ
    assert calls[1].endswith("start_model.pt") and os.path.exists(calls[1])
    assert torch.load(tmp_path / "finetune.ckpt", weights_only=True)["init_from"] == str(tmp_path / "init.pt")
