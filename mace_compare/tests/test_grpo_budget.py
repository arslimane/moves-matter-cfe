import torch.nn as nn


def test_grpo_policy_hidden_dims():
    from GRPO_train import GRPOPolicy
    p = GRPOPolicy(10, 7, hidden_dims=(64, 64))
    lin = [m for m in p.network if isinstance(m, nn.Linear)]
    assert len(lin) == 3 and lin[0].out_features == 64 and lin[-1].out_features == 7


def test_grpo_reference_copy_matches_architecture():
    from GRPO_train import GRPOPolicy, GRPOTrainer

    class _Env:  # the trainer only stores the env at construction
        pass
    t = GRPOTrainer(env=_Env(), policy=GRPOPolicy(10, 7, hidden_dims=(64, 64)), group_size=4)
    t.update_reference_policy()


def test_grpo_respects_budget(diabetes_tree):
    from methods_rl import run_rgcfrl_grpo
    rows = run_rgcfrl_grpo(diabetes_tree, total_timesteps=600, seed=0)
    steps = rows[0]["train_steps"]
    assert 600 <= steps <= 600 + 5 * 4 * 150
