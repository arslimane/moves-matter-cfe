"""
RL-policy drivers for OUR method on the MACE bridge.

Our method = the reward-guided counterfactual env (PPOEnv, whose reward already
combines validity+proximity+sparsity+plausibility). Different *policies* optimize
that reward: PPO / A2C / DQN / DoubleDQN (SB3) and GRPO (project trainer).

A thin gymnasium adapter bridges the project's old-`gym` env to SB3 2.x.
"""

import os
import sys
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "CounterFactualExplanations_clean"))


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

    # generation: deterministic rollouts, keep nearest valid flip per factual
    inner.use_random_sampling = False
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        # locate this factual's row index in the env csv (match feature values)
        factual = task.factuals.iloc[sid][cols].values.astype(float)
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
        found = best_cf is not None
        if found:
            dist = task.mace_distance(factual, best_cf)
            nchg = int(np.sum(np.asarray(factual) != np.asarray(best_cf)))
        else:
            dist, nchg = np.nan, np.nan
        rows.append(dict(method=algo, dataset=task.dataset_name, model=task.model_class,
                         sample=sid, found=int(found), distance=dist, sparsity=nchg,
                         time=secs + train_time / len(task.factuals)))
    return rows


def _find_row(inner, factual):
    """Index of the env-csv row equal to the factual feature vector (fallback 0)."""
    data = inner.tab_dataset.iloc[:, :-1].values.astype(float)
    diff = np.abs(data - factual.reshape(1, -1)).sum(axis=1)
    return int(np.argmin(diff))


# --------------------------------------------------------------------------- #
# RGCF-RL: the SAME action space + reward as RGCF, optimized by a learned policy
# (RGCFEnv) instead of RGCF's search. Drivers below mirror run_rl / run_grpo but
# build RGCFEnv(task) so the only thing that changes is the policy.
# --------------------------------------------------------------------------- #
def _make_rgcf_env(task, max_steps=150, random_sampling=True):
    from rgcf_env import RGCFEnv
    return RGCFEnv(task, max_steps=max_steps, use_random_sampling=random_sampling)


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
        j, v = inner.action_map[int(a)]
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

    # ---- generation: budget-aware rollouts + refinement -----------------------
    inner.train_mode = False           # disable stagnation penalty at eval
    inner.use_random_sampling = False
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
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
        if best_cf is None and best_state is not None:    # refinement fallback
            cf = _refine(inner, task, model, best_state, inner.target)
            if cf is not None:
                best_cf, best_d = cf, task.mace_distance(inner.original_features, cf)
        secs = time.perf_counter() - t1
        found = best_cf is not None
        if found:
            dist = task.mace_distance(factual, best_cf)
            nchg = int(np.sum(np.asarray(factual) != np.asarray(best_cf)))
        else:
            dist, nchg = np.nan, np.nan
        rows.append(dict(method=f"rgcfrl_{algo}", dataset=task.dataset_name,
                         model=task.model_class, sample=sid, found=int(found),
                         distance=dist, sparsity=nchg,
                         time=secs + train_time / len(task.factuals)))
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
        j, v = env.action_map[int(a)]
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


def run_rgcfrl_grpo(task, total_iterations=6, steps_per_iteration=6, max_steps=150,
                    tries=10, phases=3, patience=8):
    """RGCF action space + reward via GRPO, with coverage-aware curriculum,
    stagnation penalty, and budget-aware generation + refinement."""
    import torch
    from GRPO_train import GRPOTrainer, GRPOPolicy
    env = _make_rgcf_env(task, max_steps=max_steps, random_sampling=True)
    policy = GRPOPolicy(env.observation_space.shape[0], env.action_space.n)
    trainer = GRPOTrainer(env=env, policy=policy, group_size=4, kl_coef=0.01, mu_iterations=4)

    idx_sorted = np.argsort(env.difficulty)
    t0 = time.perf_counter()
    for p in range(phases):                                # curriculum: easy -> hard
        env.set_pool(idx_sorted[: int(round(len(idx_sorted) * (p + 1) / phases))])
        for _ in range(max(total_iterations // phases, 1)):
            trainer.update_reference_policy()
            for _ in range(steps_per_iteration):
                trainer.train_step(num_episodes=5)
    train_time = time.perf_counter() - t0

    env.train_mode = False
    env.use_random_sampling = False
    policy.eval()
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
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
        if best_cf is None and best_state is not None:
            cf = _grpo_refine(env, policy, best_state, env.target, task)
            if cf is not None:
                best_cf, best_d = cf, task.mace_distance(env.original_features, cf)
        secs = time.perf_counter() - t1
        found = best_cf is not None
        if found:
            dist = task.mace_distance(factual, best_cf)
            nchg = int(np.sum(np.asarray(factual) != np.asarray(best_cf)))
        else:
            dist, nchg = np.nan, np.nan
        rows.append(dict(method="rgcfrl_grpo", dataset=task.dataset_name,
                         model=task.model_class, sample=sid, found=int(found),
                         distance=dist, sparsity=nchg,
                         time=secs + train_time / len(task.factuals)))
    return rows


def run_grpo(task, total_iterations=6, steps_per_iteration=6, max_steps=150, tries=10):
    """Our reward optimized by the project's GRPO trainer (custom PyTorch policy)."""
    import torch
    from GRPO_env import GRPOEnv
    from GRPO_train import GRPOTrainer, GRPOPolicy
    csv = task.write_env_csv(os.path.join(HERE, "_results", f"env_{task.dataset_name}_{task.model_class}.csv"))
    env = GRPOEnv(dataset_path=csv, model=task.model, label_encoders={}, scaler=None,
                  constraints={}, use_random_sampling=True, max_steps=max_steps, verbose=0)
    policy = GRPOPolicy(env.observation_space.shape[0], env.action_space.n)
    trainer = GRPOTrainer(env=env, policy=policy, group_size=4, kl_coef=0.01, mu_iterations=4)

    t0 = time.perf_counter()
    for _ in range(total_iterations):
        trainer.update_reference_policy()
        for _ in range(steps_per_iteration):
            trainer.train_step(num_episodes=5)
    train_time = time.perf_counter() - t0

    env.use_random_sampling = False
    policy.eval()
    cols = task.input_cols
    rows = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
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
        found = best_cf is not None
        if found:
            dist = task.mace_distance(factual, best_cf)
            nchg = int(np.sum(np.asarray(factual) != np.asarray(best_cf)))
        else:
            dist, nchg = np.nan, np.nan
        rows.append(dict(method="grpo", dataset=task.dataset_name, model=task.model_class,
                         sample=sid, found=int(found), distance=dist, sparsity=nchg,
                         time=secs + train_time / len(task.factuals)))
    return rows
