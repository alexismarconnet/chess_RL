"""Supervisé à grande échelle : conversion PGN/zip -> shards (tools/prepare_supervised.py) et entraînement --data_dir."""
import os
import zipfile
import chess
import chess.pgn
import io
import numpy as np
import pytest
import torch
import train_supervised as ts
from environment.board_encoder import board_to_tensor, decode_compact, move_to_action
from models import read_state_dict
from tools.prepare_supervised import prepare
from training.shards import load_shard, read_meta

GAMES = [
    # 7 demi-coups, victoire des Blancs
    '[Event "a"]\n[Result "1-0"]\n\n1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n\n',
    # sans résultat : rejetée
    '[Event "b"]\n[Result "*"]\n\n1. d4 d5 *\n\n',
    # coup illégal au 3e demi-coup : coupée, 2 positions gardées
    '[Event "c"]\n[Result "0-1"]\n\n1. e4 e5 2. Ke3 Nc6 0-1\n\n',
    # nulle, 4 demi-coups
    '[Event "d"]\n[Result "1/2-1/2"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 1/2-1/2\n\n',
    # perte au temps : exclue (le résultat ne reflète pas la position)
    '[Event "e"]\n[Result "0-1"]\n[Termination "Time forfeit"]\n\n1. e4 e5 2. Nf3 0-1\n\n',
]
PGN = "".join(GAMES)


def write_inputs(tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text(PGN)
    zpath = tmp_path / "games.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("inner.pgn", PGN)
    return str(pgn), str(zpath)


def expected_samples():
    """(tenseur, action, z) attendus, partie par partie, en rejouant les PGN directement."""
    out = []
    for text, n_keep in zip(GAMES, [7, 0, 2, 4, 0]):
        game = chess.pgn.read_game(io.StringIO(text))
        result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(game.headers["Result"])
        board = game.board()
        for move in list(game.mainline_moves())[:n_keep]:
            out.append((board_to_tensor(board), move_to_action(move, board.turn), result if board.turn == chess.WHITE else -result))
            board.push(move)
    return out


def read_all(out_dir):
    meta = read_meta(out_dir)
    parts = [load_shard(out_dir, name, mmap=False) for name in meta["train_shards"]]
    return meta, [np.concatenate([p[i] for p in parts]) for i in range(3)]


@pytest.mark.parametrize("source", ["pgn", "zip"])
def test_prepare_shards_content(tmp_path, source):
    pgn, zpath = write_inputs(tmp_path)
    out = str(tmp_path / f"shards_{source}")
    prepare([pgn if source == "pgn" else zpath], out, workers=2, shard_size=5, val_every=0, quiet=True)
    meta, (compact, action, z) = read_all(out)
    expected = expected_samples()
    assert meta["games"] == 3 and meta["rejected"]["no_result"] == 1 and meta["truncated_games"] == 1
    assert meta["rejected"]["termination"] == 1 and meta["encoding_version"] == 2
    assert meta["rejected_terminations"] == {"Time forfeit": 1}
    assert meta["shard_sizes"] == [5, 5, 3] and meta["train_positions"] == len(expected) == 13
    assert meta["val_positions"] == 0
    assert np.array_equal(decode_compact(compact), np.stack([e[0] for e in expected]))
    assert action.tolist() == [e[1] for e in expected]
    assert z.tolist() == [e[2] for e in expected]


def test_prepare_val_split_is_stable_and_refuses_overwrite(tmp_path):
    pgn, _ = write_inputs(tmp_path)
    metas = []
    for i in range(2):
        out = str(tmp_path / f"s{i}")
        metas.append(prepare([pgn], out, workers=2, shard_size=100, val_every=2, quiet=True))
    m = metas[0]
    assert m["train_games"] + m["val_games"] == 3 and m["train_positions"] + m["val_positions"] == 13
    assert {k: v for k, v in metas[0].items() if k != "seconds"} == {k: v for k, v in metas[1].items() if k != "seconds"}
    with pytest.raises(FileExistsError):
        prepare([pgn], str(tmp_path / "s0"), workers=1, quiet=True)
    prepare([pgn], str(tmp_path / "s0"), workers=1, overwrite=True, quiet=True)


def shards_for_training(tmp_path):
    pgn, _ = write_inputs(tmp_path)
    big = tmp_path / "big.pgn"
    big.write_text(PGN * 6)   # 78 positions
    out = str(tmp_path / "train_shards")
    prepare([str(big)], out, workers=2, shard_size=20, val_every=0, quiet=True)
    return out


def run_args(data_dir, save_path, *extra):
    return ["--data_dir", data_dir, "--save_path", save_path, "--device", "cpu", "--blocks", "1", "--channels", "8",
            "--epochs", "2", "--batch_size", "8", "--mix_shards", "2", "--warmup_steps", "3", "--no-strength_eval", *extra]


def test_train_from_shards_and_resume_is_exact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # logs/ du CSV dans tmp_path
    data = shards_for_training(tmp_path)

    # Run complet de référence
    ref = str(tmp_path / "ref.pt")
    ts.train_supervised(run_args(data, ref))
    ckpt = torch.load(ts.ckpt_path_for(ref), weights_only=True)
    assert ckpt["step"] == ckpt["total_steps"] > 10
    assert all(torch.isfinite(t).all() for t in read_state_dict(ref).values())

    # Un nouveau lancement sur un fichier existant est refusé (protège les modèles existants)
    assert ts.train_supervised(run_args(data, ref)) is None and \
        torch.load(ts.ckpt_path_for(ref), weights_only=True)["step"] == ckpt["step"]

    # Run interrompu (Ctrl+C simulé au 6e pas d'entraînement), puis --resume : mêmes poids à la fin
    part = str(tmp_path / "part.pt")
    real = ts.compute_losses
    calls = {"n": 0}

    def interrupting(*a, **k):
        if torch.is_grad_enabled():
            calls["n"] += 1
            if calls["n"] == 6:
                raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(ts, "compute_losses", interrupting)
    ts.train_supervised(run_args(data, part))
    assert torch.load(ts.ckpt_path_for(part), weights_only=True)["step"] == 5
    monkeypatch.setattr(ts, "compute_losses", real)
    ts.train_supervised(["--data_dir", data, "--save_path", part, "--device", "cpu", "--resume"])

    a, b = read_state_dict(ref), read_state_dict(part)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(name.startswith("supervised_") for name in os.listdir(tmp_path / "logs"))


def test_resume_without_checkpoint_is_an_error(tmp_path, capsys):
    data = shards_for_training(tmp_path)
    assert ts.train_supervised(run_args(data, str(tmp_path / "none.pt"), "--resume")) is None
    assert "rien à reprendre" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "none.pt")


def test_pgn_mode_still_works(tmp_path):
    pgn, _ = write_inputs(tmp_path)
    save = str(tmp_path / "pgn_mode.pt")
    ts.train_supervised(["--pgn_path", pgn, "--save_path", save, "--epochs", "1", "--fresh", "--val_fraction", "0"])
    assert os.path.exists(save)


def test_old_encoding_shards_are_refused(tmp_path, capsys):
    import json
    data = shards_for_training(tmp_path)
    meta_path = os.path.join(data, "meta.json")
    meta = json.load(open(meta_path))
    meta["encoding_version"] = 1
    json.dump(meta, open(meta_path, "w"))
    assert ts.train_supervised(run_args(data, str(tmp_path / "old.pt"))) is None
    assert "Reconvertissez" in capsys.readouterr().out


def test_best_model_is_saved_with_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pgn, _ = write_inputs(tmp_path)
    big = tmp_path / "big.pgn"
    big.write_text("".join(g.replace('[Event "', f'[Event "{i}') for i in range(8) for g in GAMES))
    data = str(tmp_path / "val_shards")
    meta = prepare([str(big)], data, workers=2, shard_size=20, val_every=3, quiet=True)
    assert meta["val_positions"] > 0
    save = str(tmp_path / "with_val.pt")
    assert ts.train_supervised(run_args(data, save)) is not None
    assert os.path.exists(ts.best_path_for(save))


def test_overfitting_detection():
    assert not ts.overfitting([(0.9, 0.8), (0.8, 0.7), (0.7, 0.6)])
    assert ts.overfitting([(0.9, 0.6), (0.8, 0.65), (0.7, 0.7)])
    assert not ts.overfitting([(0.9, 0.6), (0.8, 0.65)])
