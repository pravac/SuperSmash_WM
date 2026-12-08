import torch

from src.model import MeleeWorldModel


def test_world_model_shapes():
    model = MeleeWorldModel(hidden_size=32)
    state = torch.zeros(4, 120, 2, 12)
    controller = torch.zeros(4, 120, 2, 12)
    output = model(state, controller)

    assert output["state_delta"].shape == (4, 120, 2, 12)
    assert output["action_logits"].shape == (4, 120, 2, 525)


def test_hidden_state_carries_across_calls():
    torch.manual_seed(0)
    model = MeleeWorldModel(hidden_size=32)
    state = torch.randn(1, 6, 2, 12)
    controller = torch.randn(1, 6, 2, 12)
    full = model(state, controller)["state_delta"]

    first = model(state[:, :3], controller[:, :3])
    second = model(state[:, 3:], controller[:, 3:], first["hidden"])
    assert torch.allclose(full[:, 3:], second["state_delta"], atol=1e-6)
