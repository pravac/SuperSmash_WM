import torch

from src.model import MeleeWorldModel


def test_world_model_shapes():
    model = MeleeWorldModel(hidden_size=32)
    state = torch.zeros(4, 120, 2, 12)
    controller = torch.zeros(4, 120, 2, 12)
    output = model(state, controller)

    assert output["state_delta"].shape == (4, 120, 2, 12)
    assert output["action_logits"].shape == (4, 120, 2, 400)
