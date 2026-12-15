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


def categorical_inputs(batch, frames):
    return {
        "action": torch.randint(0, 525, (batch, frames, 2)),
        "character": torch.tensor([[2, 20]] * batch),
        "stage": torch.tensor([[31]] * batch),
    }


def test_embedded_models_shapes():
    for core in ("gru", "transformer"):
        model = MeleeWorldModel(hidden_size=32, core=core, embed=True)
        output = model(torch.zeros(3, 10, 2, 12), torch.zeros(3, 10, 2, 12), **categorical_inputs(3, 10))
        assert output["state_delta"].shape == (3, 10, 2, 12)
        assert output["action_logits"].shape == (3, 10, 2, 525)


def test_transformer_is_causal_and_cache_matches_full_pass():
    torch.manual_seed(0)
    model = MeleeWorldModel(hidden_size=32, core="transformer", embed=True).eval()
    state, controller = torch.randn(1, 6, 2, 12), torch.randn(1, 6, 2, 12)
    ids = categorical_inputs(1, 6)
    full = model(state, controller, **ids)["state_delta"]

    changed = state.clone()
    changed[:, 4:] += 5.0  # future frames must not affect earlier predictions
    assert torch.allclose(full[:, :4], model(changed, controller, **ids)["state_delta"][:, :4], atol=1e-5)

    first_ids = {k: (v[:, :3] if k == "action" else v) for k, v in ids.items()}
    rest_ids = {k: (v[:, 3:] if k == "action" else v) for k, v in ids.items()}
    first = model(state[:, :3], controller[:, :3], **first_ids)
    second = model(state[:, 3:], controller[:, 3:], first["hidden"], **rest_ids)
    assert torch.allclose(full[:, 3:], second["state_delta"], atol=1e-5)


def test_old_gru_checkpoint_keys_still_load():
    old_keys = {"gru.weight_ih_l0", "delta_head.weight", "action_head.weight"}
    assert old_keys <= set(MeleeWorldModel().state_dict())


def test_mlp_and_rssm_cores_step_like_full_sequence():
    for core in ("mlp", "rssm"):
        torch.manual_seed(0)
        model = MeleeWorldModel(hidden_size=32, core=core, embed=True, stoch_groups=4, stoch_classes=4).eval()
        ids = categorical_inputs(2, 7)
        state, controller = torch.randn(2, 7, 2, 12), torch.randn(2, 7, 2, 12)
        full = model(state, controller, **ids)["state_delta"]
        assert full.shape == (2, 7, 2, 12)
        out, hidden = None, None
        for t in range(7):
            out = model(state[:, t:t + 1], controller[:, t:t + 1], hidden, action=ids["action"][:, t:t + 1],
                        character=ids["character"], stage=ids["stage"])
            hidden = out["hidden"]
            assert torch.allclose(full[:, t:t + 1], out["state_delta"], atol=1e-5), (core, t)


def test_mlp_sees_only_its_window():
    torch.manual_seed(0)
    model = MeleeWorldModel(hidden_size=16, core="mlp", mlp_window=2).eval()
    state, controller = torch.randn(1, 5, 2, 12), torch.randn(1, 5, 2, 12)
    changed = state.clone()
    changed[:, 0] += 5  # outside the 2-frame window of the last frame
    assert torch.allclose(model(state, controller)["state_delta"][:, -1], model(changed, controller)["state_delta"][:, -1])


def test_rssm_returns_kl_loss_with_free_bits():
    model = MeleeWorldModel(hidden_size=16, core="rssm", stoch_groups=4, stoch_classes=4).train()
    output = model(torch.randn(3, 5, 2, 12), torch.randn(3, 5, 2, 12))
    assert output["aux_loss"].ndim == 0 and float(output["aux_loss"]) >= 0.6 - 1e-6  # 0.5 + 0.1 times >= 1 nat
    output["aux_loss"].backward()
