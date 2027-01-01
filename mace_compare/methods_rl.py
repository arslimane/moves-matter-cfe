"""RL drivers: SB3 (PPO/A2C/DQN/DDQN) and GRPO on the generic env (PPOEnv) and
on RGCFEnv. Includes a gym -> gymnasium adapter for SB3 2.x."""

import os
import sys
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "CounterFactualExplanations_clean"))

from metrics import build_row  # noqa: E402


class GymnasiumAdapter(gym.Env):
    """Wrap the project's old-gym PPOEnv to the gymnasium 5-tuple API for SB3."""

    def __init__(self, inner):
        self.inner = inner
        n = inner.action_space.n
        self.action_space = spaces.Discrete(n)
        shape = inner.observation_space.shape
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        obs = self.inner.reset()
        return np.asarray(obs, dtype=np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.inner.step(int(action))
        return np.asarray(obs, dtype=np.float32), float(reward), bool(done), False, info

    @property
    def current_instance_idx(self):
        return self.inner.current_instance_idx

    @current_instance_idx.setter
    def current_instance_idx(self, v):
        self.inner.current_instance_idx = v


def _make_env(task, max_steps=150, random_sampling=True):
    from PPO_env import PPOEnv
    csv = task.write_env_csv(os.path.join(HERE, "_results", f"env_{task.dataset_name}_{task.model_class}.csv"))
    inner = PPOEnv(dataset_path=csv, model=task.model, label_encoders={}, scaler=None,
                   constraints={}, use_random_sampling=random_sampling,
                   max_steps=max_steps, verbose=0)
    return inner


def _algo(name):
    from stable_baselines3 import PPO, A2C, DQN
    return {"ppo": PPO, "a2c": A2C, "dqn": DQN, "ddqn": DQN}[name]


def run_rl(task, algo="ppo", total_timesteps=20000, max_steps=150, tries=10, seed=0):
    """Train an SB3 policy on the bridge env, then greedily generate CFs."""
    inner = _make_env(task, max_steps=max_steps, random_sampling=True)
    _restrict_to_train(inner, task, seed=seed)
    env = GymnasiumAdapter(inner)

    Algo = _algo(algo)
    kwargs = dict(policy="MlpPolicy", env=env, verbose=0, seed=seed)
    if algo == "ddqn":
        # SB3 DQN with a target net; emulate Double-DQN behaviour via larger target sync.
        kwargs.update(target_update_interval=1000)
    model = Algo(**kwargs)
    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps)
    train_time = time.perf_counter() - t0
    train_queries = task.black_box.rows
    train_steps = int(model.num_timesteps)

    # generation: deterministic rollouts, keep nearest valid flip per factual
    inner.use_random_sampling = False
    cols = task.input_cols
    rgcf = _refiner(task)
    rows = []
    for sid in range(len(task.factuals)):
        # locate this factual's row index in the env csv (match feature values)
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        orig, target = _orig_target(task, factual)  # before reset: not charged to generation
        task.black_box.reset()
        idx = _find_row(inner, factual)
        inner.current_instance_idx = idx
        best_cf, best_d = None, np.inf
        t1 = time.perf_counter()
        for _ in range(tries):
            obs = inner.reset()
            done = False
            steps = 0
            while not done and steps < max_steps:
                a, _ = model.predict(np.asarray(obs, np.float32), deterministic=False)
                obs, r, done, info = inner.step(int(a))
                steps += 1
                if info["counterfactual_found"]:
                    cf = task.round_ints(info["modified_features"])
                    d = task.mace_distance(inner.original_features, cf)
                    if d < best_d:
                        best_d, best_cf = d, cf
                    break
        secs = time.perf_counter() - t1
        rows.extend(_raw_and_refined(task, rgcf, algo, sid, factual, orig, target, best_cf, secs,
                                     train_time, train_queries, int(best_cf is not None)))
    for r in rows:
        r["train_steps"] = train_steps
    return rows


def _refiner(task):
    """The RGCF refinement (sparsify + shrink) used for the +R rows of every policy."""
    from our_method import RGCF
    return RGCF(task, n_grid=getattr(task, "n_grid", 9))


def _orig_target(task, factual):
    orig = task.round_ints(factual)
    return orig, 1 - task.predict_row(orig)


def _raw_and_refined(task, rgcf, name, sid, factual, original, target, best_cf, secs,
                     train_time, train_queries, found_rollout):
    """Rows for the raw policy output and for it after RGCF refinement (+R), from one
    training run. The +R row's time and queries include the raw generation."""
    if best_cf is not None and task.predict_row(best_cf) != target:
        best_cf = None  # envs detect the flip before integer rounding: re-check the rounded answer
    q_raw = task.black_box.rows
    raw = build_row(task, name, sid, factual, best_cf, best_cf is not None, secs, train_time,
                    queries=q_raw, train_queries=train_queries)
    cf_r, t0 = best_cf, time.perf_counter()
    if best_cf is not None:
        cf_r = rgcf.refine_cf(original, best_cf, target)
    ref = build_row(task, f"{name}_r", sid, factual, cf_r, cf_r is not None,
                    secs + time.perf_counter() - t0, train_time,
                    queries=task.black_box.rows, train_queries=train_queries)
    raw["found_rollout"] = ref["found_rollout"] = found_rollout
    ref["refine_moved"] = int(best_cf is not None and not np.array_equal(cf_r, best_cf))
    return [raw, ref]


GRPO_HIDDEN = (64, 64)  # same network as the SB3 policies' default MlpPolicy


def _seed_everything(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _restrict_to_train(env, task, seed=0):
    """Generic envs sample episodes over their whole CSV; draw training episodes from training-split
    rows only (generation sets current_instance_idx with random sampling off, so it is unaffected)."""
    from rgcf_env import train_positions
    pool = train_positions(task, env.tab_dataset.iloc[:, :-1].values)
    rng = np.random.default_rng(seed)
    orig = env.reset

    def reset(*args, **kwargs):
        if not env.use_random_sampling or args or kwargs.get("instance_idx") is not None:
            return orig(*args, **kwargs)
        env.current_instance_idx = int(rng.choice(pool))
        env.use_random_sampling = False
        try:
            return orig(*args, **kwargs)
        finally:
            env.use_random_sampling = True
    env.reset = reset


def _count_steps(env):
    """Count env.step calls in env.total_steps (the trainer calls env.step internally)."""
    env.total_steps = 0
    orig = env.step

    def counted(action):
        env.total_steps += 1
        return orig(action)
    env.step = counted


def _train_grpo_until(trainer, env, budget, steps_per_iteration):
    """GRPO updates until `budget` environment steps; reference refreshed every iteration."""
    while env.total_steps < budget:
        trainer.update_reference_policy()
        for _ in range(steps_per_iteration):
            trainer.train_step(num_episodes=5)
            if env.total_steps >= budget:
                break


def _find_row(inner, factual):
    """Index of the env-csv row equal to the factual feature vector (fallback 0)."""
    data = inner.tab_dataset.iloc[:, :-1].values.astype(float)
    diff = np.abs(data - factual.reshape(1, -1)).sum(axis=1)
    return int(np.argmin(diff))


# --------------------------------------------------------------------------- #
# RGCF-RL drivers: same action space + reward, learned policy (RGCFEnv).
# --------------------------------------------------------------------------- #
def _make_rgcf_env(task, max_steps=150, random_sampling=True):
    from rgcf_env import RGCFEnv
    return RGCFEnv(task, max_steps=max_steps, use_random_sampling=random_sampling,
                   n_grid=getattr(task, "n_grid", 9),
                   value_source=getattr(task, "value_source", "quantile"))


def _action_scores(model, obs):
    """Per-action preference of the policy (action probs, or Q-values for DQN)."""
    import torch
    try:
        t, _ = model.policy.obs_to_tensor(np.asarray(obs, np.float32))
        with torch.no_grad():
            if hasattr(model.policy, "get_distribution"):       # PPO / A2C
                p = model.policy.get_distribution(t).distribution.probs[0]
                return p.cpu().numpy()
            if hasattr(model.policy, "q_net"):                  # DQN / Double-DQN
                return model.policy.q_net(t)[0].cpu().numpy()
    except Exception:
        pass
    return None


def _refine(inner, task, model, best_state, target):
    """Budget-aware local refinement: from the closest-to-flip candidate, scan the
    single edits (ordered by the policy's preference) and keep the nearest that flips.
    Scanning the full action set makes this a reliable coverage fallback."""
    inner.modified_features = np.asarray(best_state, dtype=float).copy()
    scores = _action_scores(model, inner._get_observation())
    order = (np.argsort(scores)[::-1] if scores is not None
             else np.arange(len(inner.action_map)))
    best_cf, best_d = None, np.inf
    for a in order:
        j, v = inner.action_value(int(a), best_state)
        d = inner.rgcf.direction[j]
        if (d == "inc" and v < inner.original_features[j]) or \
           (d == "dec" and v > inner.original_features[j]):
            continue
        cand = np.asarray(best_state, dtype=float).copy()
        cand[j] = v
        cand = task.round_ints(cand)
        if task.predict_row(cand) == target:
            dd = task.mace_distance(inner.original_features, cand)
            if dd < best_d:
                best_d, best_cf = dd, cand
    return best_cf


def run_rgcfrl(task, algo="ppo", total_timesteps=20000, max_steps=150, tries=10,
               seed=0, phases=3, patience=8):
    """RGCF action space + reward, optimized by an SB3 policy, with a coverage-aware
    curriculum (training), a stagnation penalty (in the env), and budget-aware
    generation with policy-guided refinement."""
    inner = _make_rgcf_env(task, max_steps=max_steps, random_sampling=True)
    env = GymnasiumAdapter(inner)

    Algo = _algo(algo)
    kwargs = dict(policy="MlpPolicy", env=env, verbose=0, seed=seed)
    if algo == "ddqn":
        kwargs.update(target_update_interval=1000)
    model = Algo(**kwargs)

    # ---- coverage-aware curriculum: train easy->hard over `phases` stages -----
    t0 = time.perf_counter()
    idx_sorted = np.argsort(inner.difficulty)             # easy (low confidence) first
    per_phase = max(total_timesteps // phases, 1)
    for p in range(phases):
        keep = idx_sorted[: int(round(len(idx_sorted) * (p + 1) / phases))]
        inner.set_pool(keep)
        model.learn(total_timesteps=per_phase, reset_num_timesteps=(p == 0))
    train_time = time.perf_counter() - t0
    train_queries = task.black_box.rows
    train_steps = int(model.num_timesteps)

    # ---- generation: budget-aware rollouts + refinement -----------------------
    inner.train_mode = False           # disable stagnation penalty at eval
    inner.use_random_sampling = False
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        task.black_box.reset()
        inner.current_instance_idx = _find_row(inner, factual)
        best_cf, best_d = None, np.inf
        best_state, best_margin = None, -np.inf
        t1 = time.perf_counter()
        for _ in range(tries):
            obs = inner.reset()
            done, steps, stag, loc = False, 0, 0, inner._best_margin
            while not done and steps < max_steps:
                a, _ = model.predict(np.asarray(obs, np.float32), deterministic=False)
                obs, r, done, info = inner.step(int(a))
                steps += 1
                m = info["margin"]
                if info["counterfactual_found"]:
                    cf = task.round_ints(info["modified_features"])
                    d = task.mace_distance(inner.original_features, cf)
                    if d < best_d:
                        best_d, best_cf = d, cf
                    break
                if m > best_margin:                       # closest-to-flip so far
                    best_margin, best_state = m, info["modified_features"].copy()
                if m > loc + 1e-4:                         # budget-aware early stop
                    loc, stag = m, 0
                else:
                    stag += 1
                if stag >= patience:                      # this episode has stalled
                    break
        found_rollout = int(best_cf is not None)
        if best_cf is None and best_state is not None:    # refinement fallback
            cf = _refine(inner, task, model, best_state, inner.target)
            if cf is not None:
                best_cf, best_d = cf, task.mace_distance(inner.original_features, cf)
        secs = time.perf_counter() - t1
        rows.extend(_raw_and_refined(task, inner.rgcf, f"rgcfrl_{algo}", sid, factual,
                                     inner.original_features, inner.target, best_cf, secs,
                                     train_time, train_queries, found_rollout))
    for r in rows:
        r["train_steps"] = train_steps
    return rows


def _grpo_refine(env, policy, best_state, target, task):
    import torch
    env.modified_features = np.asarray(best_state, dtype=float).copy()
    with torch.no_grad():
        ot = torch.FloatTensor(np.asarray(env._get_observation(), np.float32)).unsqueeze(0)
        scores = policy(ot)[0].cpu().numpy()
    order = np.argsort(scores)[::-1]
    best_cf, best_d = None, np.inf
    for a in order:
        j, v = env.action_value(int(a), best_state)
        d = env.rgcf.direction[j]
        if (d == "inc" and v < env.original_features[j]) or \
           (d == "dec" and v > env.original_features[j]):
            continue
        cand = np.asarray(best_state, dtype=float).copy(); cand[j] = v
        cand = task.round_ints(cand)
        if task.predict_row(cand) == target:
            dd = task.mace_distance(env.original_features, cand)
            if dd < best_d:
                best_d, best_cf = dd, cand
    return best_cf


def run_rgcfrl_grpo(task, total_timesteps=20000, seed=0, steps_per_iteration=6, max_steps=150,
                    tries=10, phases=3, patience=8):
    """RGCF action space + reward via GRPO, with coverage-aware curriculum,
    stagnation penalty, and budget-aware generation + refinement."""
    import torch
    from GRPO_train import GRPOTrainer, GRPOPolicy
    _seed_everything(seed)
    env = _make_rgcf_env(task, max_steps=max_steps, random_sampling=True)
    env.rng = np.random.default_rng(seed)
    _count_steps(env)
    policy = GRPOPolicy(env.observation_space.shape[0], env.action_space.n, hidden_dims=GRPO_HIDDEN)
    trainer = GRPOTrainer(env=env, policy=policy, group_size=4, kl_coef=0.01, mu_iterations=4)

    idx_sorted = np.argsort(env.difficulty)
    t0 = time.perf_counter()
    for p in range(phases):                                # curriculum: easy -> hard
        env.set_pool(idx_sorted[: int(round(len(idx_sorted) * (p + 1) / phases))])
        _train_grpo_until(trainer, env, total_timesteps * (p + 1) // phases, steps_per_iteration)
    train_time = time.perf_counter() - t0
    train_queries = task.black_box.rows
    train_steps = env.total_steps

    env.train_mode = False
    env.use_random_sampling = False
    policy.eval()
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        task.black_box.reset()
        env.current_instance_idx = _find_row(env, factual)
        best_cf, best_d = None, np.inf
        best_state, best_margin = None, -np.inf
        t1 = time.perf_counter()
        for _ in range(tries):
            obs = env.reset()
            done, steps, stag, loc = False, 0, 0, env._best_margin
            while not done and steps < max_steps:
                with torch.no_grad():
                    ot = torch.FloatTensor(np.asarray(obs, np.float32)).unsqueeze(0)
                    a, _ = policy.get_action_and_log_prob(ot, deterministic=False)
                obs, r, done, info = env.step(int(a.item()))
                steps += 1
                m = info["margin"]
                if info["counterfactual_found"]:
                    cf = task.round_ints(info["modified_features"])
                    d = task.mace_distance(env.original_features, cf)
                    if d < best_d:
                        best_d, best_cf = d, cf
                    break
                if m > best_margin:
                    best_margin, best_state = m, info["modified_features"].copy()
                if m > loc + 1e-4:
                    loc, stag = m, 0
                else:
                    stag += 1
                if stag >= patience:
                    break
        found_rollout = int(best_cf is not None)
        if best_cf is None and best_state is not None:
            cf = _grpo_refine(env, policy, best_state, env.target, task)
            if cf is not None:
                best_cf, best_d = cf, task.mace_distance(env.original_features, cf)
        secs = time.perf_counter() - t1
        rows.extend(_raw_and_refined(task, env.rgcf, "rgcfrl_grpo", sid, factual,
                                     env.original_features, env.target, best_cf, secs,
                                     train_time, train_queries, found_rollout))
    for r in rows:
        r["train_steps"] = train_steps
    return rows


def run_grpo(task, total_timesteps=20000, seed=0, steps_per_iteration=6, max_steps=150, tries=10):
    """Our reward optimized by the project's GRPO trainer (custom PyTorch policy)."""
    import torch
    from GRPO_env import GRPOEnv
    from GRPO_train import GRPOTrainer, GRPOPolicy
    csv = task.write_env_csv(os.path.join(HERE, "_results", f"env_{task.dataset_name}_{task.model_class}.csv"))
    _seed_everything(seed)
    env = GRPOEnv(dataset_path=csv, model=task.model, label_encoders={}, scaler=None,
                  constraints={}, use_random_sampling=True, max_steps=max_steps, verbose=0)
    _restrict_to_train(env, task, seed=seed)
    _count_steps(env)
    policy = GRPOPolicy(env.observation_space.shape[0], env.action_space.n, hidden_dims=GRPO_HIDDEN)
    trainer = GRPOTrainer(env=env, policy=policy, group_size=4, kl_coef=0.01, mu_iterations=4)

    t0 = time.perf_counter()
    _train_grpo_until(trainer, env, total_timesteps, steps_per_iteration)
    train_time = time.perf_counter() - t0
    train_queries = task.black_box.rows
    train_steps = env.total_steps

    env.use_random_sampling = False
    policy.eval()
    cols = task.input_cols
    rgcf = _refiner(task)
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        orig, target = _orig_target(task, factual)
        task.black_box.reset()
        env.current_instance_idx = _find_row(env, factual)
        best_cf, best_d = None, np.inf
        t1 = time.perf_counter()
        for _ in range(tries):
            obs = env.reset()
            done, steps = False, 0
            while not done and steps < max_steps:
                with torch.no_grad():
                    ot = torch.FloatTensor(np.asarray(obs, np.float32)).unsqueeze(0)
                    a, _ = policy.get_action_and_log_prob(ot, deterministic=False)
                obs, r, done, info = env.step(int(a.item()))
                steps += 1
                if info["counterfactual_found"]:
                    cf = task.round_ints(info["modified_features"])
                    d = task.mace_distance(env.original_features, cf)
                    if d < best_d:
                        best_d, best_cf = d, cf
                    break
        secs = time.perf_counter() - t1
        rows.extend(_raw_and_refined(task, rgcf, "grpo", sid, factual, orig, target, best_cf, secs,
                                     train_time, train_queries, int(best_cf is not None)))
    for r in rows:
        r["train_steps"] = train_steps
    return rows
