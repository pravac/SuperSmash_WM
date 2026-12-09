import torch

from src.imagine import WorldModel, imagine, reward
from src.model import MeleeWorldModel
from src.policy import MeleePolicy, kl_divergence, log_prob, sample_controller
from src.train_agent import advantages


def raw(percent0=0.0, percent1=0.0, stocks0=4.0, stocks1=4.0):
    state = torch.zeros(1, 2, 12)
    state[0, 0, 4], state[0, 1, 4], state[0, 0, 10], state[0, 1, 10] = percent0, percent1, stocks0, stocks1
    return state


def test_reward_counts_damage_and_stocks():
    standing = torch.tensor([[14, 14]])
    value, damage, lost = reward(raw(10, 20), raw(15, 32), standing, standing)
    assert torch.allclose(value, torch.tensor([0.01 * (12 - 5)]))
    value, _, lost = reward(raw(50, 120, 4, 4), raw(50, 0, 4, 3), standing, standing)
    assert lost.tolist() == [[0.0, 1.0]] and torch.allclose(value, torch.tensor([1.0]))
    # KO'd: the opponent enters DEAD_DOWN (action 0) while the stock count has not changed yet
    value, _, lost = reward(raw(50, 120), raw(50, 120), standing, torch.tensor([[14, 0]]))
    assert lost.tolist() == [[0.0, 1.0]] and torch.allclose(value, torch.tensor([1.0]))


def test_log_prob_and_kl():
    torch.manual_seed(0)
    policy = MeleePolicy(hidden_size=8, action_classes=16)
    args = (torch.randn(2, 3, 2, 12), torch.randint(0, 16, (2, 3, 2)), torch.zeros(2, 3, 12),
            torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long))
    output = policy(*args)
    assert log_prob(output, sample_controller(output)).shape == (2, 3)
    assert torch.allclose(kl_divergence(output, output), torch.zeros(2, 3), atol=1e-5)


def test_advantages_stop_at_terminal_and_bootstrap_at_cutoff():
    rewards = torch.tensor([[0.0, 1.0]])
    values = torch.tensor([[0.0, 0.0, 10.0]])
    alive = torch.ones(1, 2)
    cut = advantages(rewards, values, alive, torch.zeros(1, 2), gamma=1.0, lam=1.0)
    over = advantages(rewards, values, alive, torch.tensor([[0.0, 1.0]]), gamma=1.0, lam=1.0)
    assert cut[0, 1] == 11.0 and over[0, 1] == 1.0


def test_imagine_end_to_end_with_tiny_models():
    torch.manual_seed(0)
    world = WorldModel(MeleeWorldModel(hidden_size=8, action_classes=16, embed=True), torch.zeros(12),
                       torch.ones(12), torch.ones(12), kinematic=True, input_next=True)
    agent, opponent = MeleePolicy(hidden_size=8, action_classes=16), MeleePolicy(hidden_size=8, action_classes=16)
    batch = {"state": torch.randn(4, 12, 2, 12), "input": torch.zeros(4, 12, 2, 12),
             "action": torch.randint(0, 16, (4, 12, 2)), "character": torch.zeros(4, 2, dtype=torch.long),
             "stage": torch.zeros(4, 1, dtype=torch.long)}
    batch["state"][..., 10] = 4.0
    rollout = imagine(world, agent, opponent, batch, context=6, horizon=5, device=torch.device("cpu"))
    assert rollout["log_prob"].shape == (4, 5) and rollout["features"].shape == (4, 6, 8)
    rollout["log_prob"].sum().backward()
    assert agent.stick_head.weight.grad is not None and opponent.stick_head.weight.grad is None
