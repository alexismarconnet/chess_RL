import torch
from agent import GreedyAgent, MCTSAgent
from models import ChessNet, load_weights, save_weights


def small_net():
    return ChessNet(num_blocks=1, hidden_dim=16)


def test_agent_save_loads_into_plain_net(tmp_path):
    path = str(tmp_path / "w.pt")
    agent = GreedyAgent(model=small_net(), device="cpu")
    agent.save(path)
    sd = torch.load(path, weights_only=True)
    assert not any(k.startswith("_orig_mod.") for k in sd)
    small_net().load_state_dict(sd)


def test_agent_loads_plain_prefixed_and_full_checkpoints(tmp_path):
    reference = small_net()
    plain = tmp_path / "plain.pt"
    prefixed = tmp_path / "prefixed.pt"
    full = tmp_path / "full.ckpt"
    torch.save(reference.state_dict(), plain)
    torch.save({f"_orig_mod.{k}": v for k, v in reference.state_dict().items()}, prefixed)
    torch.save({"model": reference.state_dict(), "optimizer": {}, "episode": 3}, full)

    for path in (plain, prefixed, full):
        agent = MCTSAgent(model=small_net(), device="cpu")
        assert agent.load(str(path))
        for k, v in reference.state_dict().items():
            assert torch.equal(agent.net.state_dict()[k], v)


def test_save_weights_on_dirless_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_weights(small_net(), "model.pt")
    load_weights(small_net(), "model.pt")


def test_load_missing_file_returns_false(tmp_path):
    assert GreedyAgent(model=small_net(), device="cpu").load(str(tmp_path / "absent.pt")) is False
