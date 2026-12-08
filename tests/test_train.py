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


def test_smooth_frames_flags_teleports():
    from src.train import smooth_frames

    state = torch.zeros(1, 3, 2, 12)
    next_state = torch.zeros(1, 3, 2, 12)
    next_state[0, 1, 0, 2] = 250.0  # player 0 teleports into frame 2
    state[0, 2, 0, 2] = 250.0
    mask = smooth_frames(state, next_state, max_speed=20.0)
    assert mask.tolist() == [[True, False, False]]
    assert smooth_frames(state, next_state, None).all()


def test_masked_mse_ignores_masked_frames():
    from src.train import masked_mse

    predicted = torch.zeros(1, 2, 2, 12)
    target = torch.zeros(1, 2, 2, 12)
    target[0, 1] = 100.0
    assert masked_mse(predicted, target, torch.tensor([[True, False]])) == 0.0
    assert masked_mse(predicted, target, torch.tensor([[True, True]])) == 5000.0


def test_unmasked_loss_matches_plain_mse():
    from torch import nn
    from src.train import masked_mse

    a, b = torch.randn(2, 5, 2, 12), torch.randn(2, 5, 2, 12)
    assert torch.allclose(masked_mse(a, b, torch.ones(2, 5, dtype=torch.bool)), nn.MSELoss()(a, b))


def test_lr_factor_warmup_and_cosine():
    from src.train import lr_factor

    assert lr_factor(5, 100, "constant") == 1.0
    assert lr_factor(0, 1000, "cosine") < lr_factor(19, 1000, "cosine") == 1.0
    assert abs(lr_factor(1000, 1000, "cosine") - 0.05) < 1e-9


def test_rollout_huber_and_clamp_run():
    ones, zeros = torch.ones(12), torch.zeros(12)
    model = MeleeWorldModel(hidden_size=16, embed=True)
    loss = sequence_loss(model, fake_batch(), torch.device("cpu"), zeros, ones, ones, True, 5, 1.0,
                         20.0, True, 20.0)
    loss.backward()
    assert torch.isfinite(loss)


def test_huber_is_linear_for_large_errors():
    from src.train import masked_huber, masked_mse

    predicted = torch.zeros(1, 1, 2, 12)
    target = torch.full((1, 1, 2, 12), 100.0)
    mask = torch.ones(1, 1, dtype=torch.bool)
    assert masked_huber(predicted, target, mask) == 99.5
    assert masked_mse(predicted, target, mask) == 10000.0


def test_input_next_feeds_the_following_frames_input():
    import torch
    from src.model import MeleeWorldModel
    from src.train import sequence_loss

    seen = []

    class Recorder(MeleeWorldModel):
        def forward(self, state, controller, *args, **kwargs):
            seen.append(controller.clone())
            return super().forward(state, controller, *args, **kwargs)

    model = Recorder(hidden_size=8, action_classes=16, embed=True)
    batch = {
        "state": torch.zeros(1, 4, 2, 12), "next_state": torch.zeros(1, 4, 2, 12),
        "action": torch.zeros(1, 4, 2, dtype=torch.long), "next_action": torch.zeros(1, 4, 2, dtype=torch.long),
        "input": torch.zeros(1, 4, 2, 12), "next_input": torch.ones(1, 4, 2, 12),
        "character": torch.zeros(1, 2, dtype=torch.long), "stage": torch.zeros(1, 1, dtype=torch.long),
    }
    args = (torch.device("cpu"), torch.zeros(12), torch.ones(12), torch.ones(12), False, 0, 1.0)
    sequence_loss(model, batch, *args, input_next=False)
    sequence_loss(model, batch, *args, input_next=True)
    assert seen[0].sum() == 0 and seen[1].min() == 1
