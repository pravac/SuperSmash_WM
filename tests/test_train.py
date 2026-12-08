import torch

from src.model import MeleeWorldModel
from src.train import sequence_loss


def fake_batch(frames=20):
    torch.manual_seed(0)
    return {
        "state": torch.randn(2, frames, 2, 12),
        "next_state": torch.randn(2, frames, 2, 12),
        "input": torch.randn(2, frames, 2, 12),
        "action": torch.randint(0, 525, (2, frames, 2)),
        "next_action": torch.randint(0, 525, (2, frames, 2)),
        "character": torch.tensor([[2, 20]] * 2),
        "stage": torch.tensor([[31]] * 2),
    }


def test_sequence_loss_with_and_without_rollout_backpropagates():
    ones, zeros = torch.ones(12), torch.zeros(12)
    for core in ("gru", "transformer"):
        model = MeleeWorldModel(hidden_size=16, core=core, embed=True)
        for kinematic in (False, True):
            for steps in (0, 5):
                model.zero_grad()
                loss = sequence_loss(model, fake_batch(), torch.device("cpu"), zeros, ones, ones,
                                     kinematic, steps, 1.0)
                loss.backward()
                assert torch.isfinite(loss)
                assert model.delta_head.weight.grad is not None
