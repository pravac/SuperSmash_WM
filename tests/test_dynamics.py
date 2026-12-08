import torch

from src.dynamics import next_state


def test_kinematic_zero_change_is_constant_velocity():
    mean = torch.tensor([1.0, 2.0, 0.5, -0.5] + [0.0] * 8)
    std = torch.tensor([50.0, 30.0, 3.0, 4.0] + [1.0] * 8)
    raw = torch.tensor([10.0, 20.0, 1.5, -2.0] + [0.0] * 8)
    state = (raw - mean) / std

    stepped = next_state(state, torch.zeros(12), mean, std, torch.ones(12), kinematic=True)
    stepped_raw = stepped * std + mean
    assert torch.allclose(stepped_raw[:4], torch.tensor([11.5, 18.0, 1.5, -2.0]), atol=1e-5)


def test_kinematic_position_follows_predicted_velocity():
    mean, std = torch.zeros(12), torch.ones(12)
    state = torch.zeros(12)
    delta = torch.zeros(12)
    delta[2], delta[3] = 2.0, -1.0  # velocity change
    delta[0] = 99.0  # ignored: position comes from velocity
    stepped = next_state(state, delta, mean, std, torch.ones(12), kinematic=True)
    assert torch.allclose(stepped[:4], torch.tensor([2.0, -1.0, 2.0, -1.0]))


def test_non_kinematic_adds_scaled_delta():
    state = torch.ones(12)
    stepped = next_state(state, torch.ones(12), torch.zeros(12), torch.ones(12), torch.full((12,), 0.5))
    assert torch.allclose(stepped, torch.full((12,), 1.5))
