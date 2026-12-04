"""Réseau v2 : formes, inférence rapide fusionnée, rejet des modèles v1, weight decay hors BN et biais."""
import chess
import numpy as np
import pytest
import torch
from engine.gpu import FastInference
from environment.board_encoder import NUM_ACTIONS, NUM_PLANES, board_to_tensor
from models import ChessNet, LegacyModelError, infer_arch, load_weights, param_groups, save_weights


def random_bn_net():
    """Petit réseau dont les statistiques BatchNorm ne sont pas triviales (sinon la fusion n'est pas testée)."""
    torch.manual_seed(0)
    net = ChessNet(num_blocks=2, hidden_dim=16)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    return net.eval()


def test_output_shapes_and_policy_layout():
    net = random_bn_net()
    x = torch.from_numpy(np.stack([board_to_tensor(chess.Board())] * 3))
    logits, values = net(x)
    assert x.shape[1] == NUM_PLANES
    assert logits.shape == (3, NUM_ACTIONS) and values.shape == (3, 1)
    assert values.abs().max() <= 1


def test_fast_inference_matches_network():
    net = random_bn_net()
    x = torch.randn(5, NUM_PLANES, 8, 8)
    with torch.no_grad():
        ref_logits, ref_values = net(x)
    logits, values = FastInference(net, "cpu")(x)
    assert torch.allclose(logits, ref_logits, atol=1e-4) and torch.allclose(values, ref_values, atol=1e-4)


def test_v1_model_is_rejected_with_clear_error(tmp_path):
    v1 = {"conv_in.weight": torch.zeros(128, 19, 3, 3), "policy_fc.weight": torch.zeros(4096, 128)}
    path = tmp_path / "old.pt"
    torch.save(v1, path)
    with pytest.raises(LegacyModelError, match="chess_RL_v1"):
        load_weights(ChessNet(num_blocks=1, hidden_dim=8), str(path))
    with pytest.raises(LegacyModelError):
        infer_arch(v1)


def test_saved_v2_model_roundtrip(tmp_path):
    net = random_bn_net()
    path = tmp_path / "m.pt"
    save_weights(net, str(path))
    other = ChessNet(**infer_arch(torch.load(path, weights_only=True)))
    load_weights(other, str(path))
    for (k, a), b in zip(net.state_dict().items(), other.state_dict().values()):
        assert torch.equal(a, b), k


def test_param_groups_exclude_batchnorm_and_biases():
    net = ChessNet(num_blocks=1, hidden_dim=8)
    decay, no_decay = param_groups(net, 1e-4)
    assert decay["weight_decay"] == 1e-4 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decay["params"]) and all(p.ndim <= 1 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(net.parameters()))
