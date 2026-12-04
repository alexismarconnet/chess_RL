"""Rapport de fin d'entraînement : encodage inverse, mesures, enregistrement, graphiques, rapport complet."""
import json
import os
import random
import xml.etree.ElementTree as ET
import chess
import numpy as np
import torch
import train_supervised as ts
from environment.board_encoder import (NUM_ACTIONS, compact_to_board, decode_compact, encode_position,
                                       legal_action_map, mirror_compact, move_to_action)
from models import ChessNet
from tests.test_elo import FAKE_ENGINE, tiny_agent
from tests.test_supervised_shards import GAMES, prepare, run_args, write_inputs
from tools.run_report import build_report, import_csv, verdict_rules
from tools.svg_charts import bar_chart, line_chart
from training.evaluation import evaluate_positions, fixed_subset, legal_actions, symmetry
from training.run_metrics import RunRecorder, read_events


def random_boards(n=150, seed=0):
    rng = random.Random(seed)
    boards = [chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1"), chess.Board("8/8/8/3pP3/8/8/8/k6K w - d6 0 2")]
    for _ in range(n):
        b = chess.Board()
        for _ in range(rng.randint(0, 100)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        boards.append(b)
    return boards


# ----------------------------------------------------------------------------
# Encodage inverse et miroir
# ----------------------------------------------------------------------------
def test_compact_to_board_and_mirror():
    for b in random_boards():
        c = encode_position(b)[1]
        r = compact_to_board(c)
        assert r.board_fen() == b.board_fen() and r.turn == b.turn and r.castling_rights == b.castling_rights
        assert set(legal_action_map(r)) == set(legal_action_map(b))
        m = mirror_compact(c)
        expected = encode_position(chess.Board(b.fen()).mirror())[1]
        expected[16] = c[16]                                    # l'historique (répétitions) n'est pas dans le FEN
        assert np.array_equal(m, expected) and np.array_equal(mirror_compact(m), c)
        t1, t2 = decode_compact(c), decode_compact(m)
        t1[12] = t2[12] = 0
        assert np.array_equal(t1, t2)


# ----------------------------------------------------------------------------
# Mesures
# ----------------------------------------------------------------------------
class FixedNet(torch.nn.Module):
    """Renvoie des sorties fixées à l'avance, lot après lot (pour des mesures calculables à la main)."""
    def __init__(self, logits, values):
        super().__init__()
        self.logits, self.values, self.i = logits, values, 0

    def forward(self, x):
        n = x.shape[0]
        out = self.logits[self.i:self.i + n], self.values[self.i:self.i + n]
        self.i += n
        return out


def positions(n=40):
    boards = random_boards(n, seed=3)[:n]
    compact = np.stack([encode_position(b)[1] for b in boards])
    played = [list(b.legal_moves)[0] for b in boards]
    action = np.array([move_to_action(m, b.turn) for m, b in zip(played, boards)], dtype=np.int16)
    z = np.array([(-1, 0, 1)[i % 3] for i in range(n)], dtype=np.int8)
    return compact, action, z


def test_metrics_of_a_perfect_and_of_a_constant_network():
    compact, action, z = positions()
    legal = legal_actions(compact)
    n = len(z)
    logits = torch.full((n, NUM_ACTIONS), -30.0)
    logits[torch.arange(n), torch.from_numpy(action.astype(np.int64))] = 30.0
    perfect = evaluate_positions(FixedNet(logits, torch.from_numpy(z.astype(np.float32))[:, None]),
                                 compact, action, z, legal, "cpu", batch_size=16)
    assert perfect["top1"] == perfect["top3"] == 1.0 and perfect["illegal_mass"] < 1e-6
    assert perfect["value_mse"] == 0 and perfect["value_r2"] == 1.0 and perfect["policy_loss"] < 1e-6

    # Logits uniformes, value toujours 0 : perte P = log(4672), masse illégale = 1 - légaux / 4672, R² <= 0
    flat = evaluate_positions(FixedNet(torch.zeros(n, NUM_ACTIONS), torch.zeros(n, 1)), compact, action, z, legal, "cpu")
    lengths = np.diff(legal[0])
    assert abs(flat["policy_loss"] - np.log(NUM_ACTIONS)) < 1e-4
    assert abs(flat["illegal_mass"] - np.mean(1 - lengths / NUM_ACTIONS)) < 1e-5
    assert abs(flat["value_mse"] - flat["value_mse_zero"]) < 1e-9 and flat["value_r2"] <= 0


def test_symmetry_is_zero_when_color_plane_is_ignored():
    compact, _, _ = positions()
    torch.manual_seed(0)
    net = ChessNet(num_blocks=1, hidden_dim=8).eval()
    with torch.no_grad():
        net.conv_in.weight[:, 12] = 0                          # plan couleur ignoré : réseau symétrique
    assert symmetry(net, compact, "cpu")["value_gap_max"] < 1e-6


# ----------------------------------------------------------------------------
# Enregistrement des courbes
# ----------------------------------------------------------------------------
def test_recorder_curves_and_update_ratio(tmp_path):
    torch.manual_seed(0)
    net = ChessNet(num_blocks=1, hidden_dim=8)
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    rec = RunRecorder(str(tmp_path), net, "cpu", interval=2)
    x = torch.randn(4, 22, 8, 8)
    for step in range(4):
        p, v = net(x)
        loss_p, loss_v = p.logsumexp(1).mean(), (v ** 2).mean()
        opt.zero_grad()
        (loss_p + loss_v).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if rec.wants_update_sample(step):
            rec.before_update()
        opt.step()
        if rec.wants_update_sample(step):
            rec.after_update()
        rec.step(loss_p, loss_v, norm if step != 2 else torch.tensor(float("inf")))
        rec.maybe_flush(step + 1, 0.01, 4, 1)
    train = [e for e in read_events(rec.path) if e["type"] == "train"]
    assert [e["step"] for e in train] == [2, 4] and all(e["steps"] == 2 for e in train)
    assert train[1]["skipped_steps"] == 1 and train[0]["skipped_steps"] == 0
    assert set(train[0]["update_ratio"]) == {"trunk", "policy", "value"}
    assert all(0 < r < 1 for r in train[0]["update_ratio"].values())
    assert train[0]["grad_norm_max"] >= train[0]["grad_norm_mean"] > 0


# ----------------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------------
def _points_outside_frame(svg: str) -> int:
    ns = "{http://www.w3.org/2000/svg}"
    root = ET.fromstring(svg)
    pts = [tuple(map(float, p.split(","))) for pl in root.iter(ns + "polyline") for p in pl.get("points").split()]
    frame = [r for r in root.iter(ns + "rect") if r.get("fill") == "none"][0]
    x, y, w, h = (float(frame.get(k)) for k in ("x", "y", "width", "height"))
    return sum(not (x - 0.5 <= px <= x + w + 0.5 and y - 0.5 <= py <= y + h + 0.5) for px, py in pts)


def test_svg_curves_stay_inside_the_frame():
    rng = random.Random(0)
    for _ in range(300):
        lo = rng.uniform(-5, 5)
        hi = lo + 10 ** rng.uniform(-4, 3)
        ys = [rng.uniform(lo, hi) for _ in range(20)]
        assert _points_outside_frame(line_chart([{"name": "a", "x": list(range(20)), "y": ys}], "t")) == 0
        logs = [abs(v) + 1e-6 for v in ys]
        assert _points_outside_frame(line_chart([{"name": "a", "x": list(range(20)), "y": logs}], "t", log_y=True)) == 0


def test_svg_charts_are_valid_xml():
    svg = line_chart([{"name": "a", "x": [1, 2, 3], "y": [0.5, None, 0.2]}, {"name": "b", "x": [1, 3], "y": [1e-3, 2e-3]}],
                     "titre <&>", hlines=[(0.3, "réf")])
    ET.fromstring(svg)
    ET.fromstring(line_chart([{"name": "r", "x": [1, 2], "y": [1e-4, 1e-2]}], "log", log_y=True))
    ET.fromstring(bar_chart(["1320", "1500"], [60.0, 40.0], "Elo", hlines=[(50, "50 %")]))
    ET.fromstring(line_chart([], "vide"))


# ----------------------------------------------------------------------------
# Rapport complet
# ----------------------------------------------------------------------------
def val_shards(tmp_path):
    pgn, _ = write_inputs(tmp_path)
    big = tmp_path / "big.pgn"
    big.write_text("".join(g.replace('[Event "', f'[Event "{i}') for i in range(8) for g in GAMES))
    data = str(tmp_path / "val_shards")
    prepare([str(big)], data, workers=2, shard_size=20, val_every=3, quiet=True)
    return data


def test_training_writes_full_report_and_resume_continues_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = val_shards(tmp_path)
    save = str(tmp_path / "runA.pt")
    real = ts.compute_losses
    calls = {"n": 0}

    def interrupting(*a, **k):
        if torch.is_grad_enabled():
            calls["n"] += 1
            if calls["n"] == 4:
                raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(ts, "compute_losses", interrupting)
    ts.train_supervised(run_args(data, save))
    monkeypatch.setattr(ts, "compute_losses", real)
    report = tmp_path / "reports" / "runA"
    assert (report / "report.md").exists()                  # rapport partiel dès l'interruption
    ts.train_supervised(run_args(data, save, "--resume"))

    events = read_events(str(report / "metrics.jsonl"))
    kinds = [e["type"] for e in events]
    assert kinds.count("launch") == 2 and kinds.count("stop") == 2 and "final" in kinds and "elo" not in kinds
    assert [e["reason"] for e in events if e["type"] == "stop"] == ["interrompu (Ctrl+C)", "terminé"]
    vals = [e for e in events if e["type"] == "val"]
    assert vals and all({"val", "train_subset", "symmetry"} <= set(e) for e in vals)
    assert all(0 <= e["val"]["top1"] <= e["val"]["top3"] <= 1 for e in vals)
    final = next(e for e in events if e["type"] == "final")
    assert final["chosen"] in final["models"] and final["models"]["final"]["n"] > 0

    md = (report / "report.md").read_text(encoding="utf-8")
    for title in ("## Verdict", "## Indicateurs clés", "## Elo contre Stockfish", "## Apprentissage", "## Identification"):
        assert title in md
    assert (report / "charts" / "loss_policy.svg").exists() and (report / "charts" / "loss_value.svg").exists()
    data_json = json.loads((report / "report.json").read_text(encoding="utf-8"))
    assert data_json["verdict"] in ("✅", "⚠️", "❌") and len(data_json["rules"]) == 7

    # Un nouveau lancement sous le même nom est refusé tant que le rapport existe
    os.remove(save)
    os.remove(ts.ckpt_path_for(save))
    assert ts.train_supervised(run_args(data, save)) is None


def test_report_with_elo_and_imported_csv(tmp_path):
    report = tmp_path / "old_run"
    rec = RunRecorder.__new__(RunRecorder)
    os.makedirs(report)
    rec.path = str(report / "metrics.jsonl")
    rec.log("launch", posthoc=True, args={"data_dir": "x"})
    csv_path = tmp_path / "old.csv"
    csv_path.write_text("time,step,epoch,lr,train_p,train_v,val_p,val_v,val_acc\n"
                        "t,100,1,0.001,3.0,0.80,3.1,0.79,0.20\nt,200,1,0.0009,2.5,0.70,2.6,0.71,0.30\n")
    import_csv(rec.log, str(csv_path))
    rec.log("elo", engine="Fake", levels=[1320], tally={"1320": [3, 2, 5]}, elo=1250.0, margin=150.0,
            num_simulations=200, movetime=0.1, games_per_level=10, model="m.pt",
            previous={"date": "d", "model": "old.pt", "elo": 958.0, "margin": 113.0})
    md = open(build_report(str(report)), encoding="utf-8").read()
    assert "1250 ± 150" in md and "+292 Elo" in md and "ancien code" in md
    assert (report / "charts" / "elo.svg").exists()
    rules = {c: s for s, c, _, _ in verdict_rules(read_events(rec.path))}
    assert rules["Perte de validation (P + V) en baisse sur le dernier quart"] == "✅"


def test_measure_elo_with_fake_engine(tmp_path):
    from engine.uci import engine_info
    from evaluate_elo import measure_elo
    _, lo, _ = engine_info(FAKE_ENGINE)
    csv_file = str(tmp_path / "elo.csv")
    res = measure_elo(tiny_agent(), "tiny", FAKE_ENGINE, "Fake", [lo], 2, 0.01, workers=0, csv_path=csv_file)
    assert sum(res["tally"][lo]) == 2 and os.path.exists(csv_file)


def test_fixed_subset_is_stable():
    arrays = (np.arange(100), np.arange(100) * 2)
    a, b = fixed_subset(arrays, 10, 0), fixed_subset(arrays, 10, 0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], 2 * a[0])
