import torch

from src.policy import (MeleePolicy, as_player, decode_controller, encode_controller, input_changed,
                        input_matches, policy_loss, sample_controller)


def controller(stick_x=0.0, trigger=0.0, a=0.0):
    values = torch.zeros(12)
    values[0], values[4], values[5] = stick_x, trigger, a
    return values


def test_encode_decode_round_trip_on_bin_centers():
    raw = torch.tensor([[-1.0, 0.125, 0.5, 1.0, 0.25, 1, 0, 0, 1, 0, 0, 1]])
    target = encode_controller(raw)
    assert torch.allclose(decode_controller(target["stick"], target["trigger"], target["buttons"]), raw)


def test_as_player_swaps_perspective():
    batch = {
        "state": torch.arange(2).float().reshape(1, 1, 2, 1).expand(1, 1, 2, 12),
        "action": torch.tensor([[[10, 20]]]),
        "character": torch.tensor([[1, 2]]),
        "stage": torch.tensor([[3]]),
        "input": torch.stack([controller(a=0.0), controller(a=1.0)]).reshape(1, 1, 2, 12),
        "next_input": torch.zeros(1, 1, 2, 12),
    }
    view = as_player(batch, 1)
    assert view["state"][0, 0, 0, 0] == 1 and view["action"][0, 0, 0] == 20
    assert view["character"].tolist() == [[2, 1]] and view["own_input"][0, 0, 5] == 1


def test_policy_shapes_loss_and_sampling():
    torch.manual_seed(0)
    model = MeleePolicy(hidden_size=16, action_classes=32)
    output = model(torch.randn(3, 5, 2, 12), torch.randint(0, 32, (3, 5, 2)), torch.zeros(3, 5, 12),
                   torch.randint(0, 30, (3, 2)), torch.randint(0, 30, (3, 1)))
    assert output["stick_logits"].shape == (3, 5, 4, 17)
    loss = policy_loss(output, torch.zeros(3, 5, 12))
    loss.backward()
    assert torch.isfinite(loss)
    for temperature in (0, 1.0):
        assert sample_controller(output, temperature).shape == (3, 5, 12)


def test_matches_and_changed():
    previous = torch.stack([controller(0.0), controller(0.0, a=1.0)])
    target = torch.stack([controller(0.0), controller(0.0, a=0.0)])
    assert input_changed(previous, target).tolist() == [False, True]
    matches = input_matches(previous, target)
    assert matches["main_stick"].all() and matches["A"].tolist() == [True, False]
