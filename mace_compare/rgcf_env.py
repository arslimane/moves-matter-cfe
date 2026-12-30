"""RGCFEnv: the RGCF action space, reward, and actionability constraints as an
RL environment. Old-gym interface (reset/step 4-tuple) for GymnasiumAdapter and
the GRPO trainer."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from our_method import RGCF


def train_positions(task, X):
    """Positions of the rows of X that occur in the task's training split."""
    keys = {np.asarray(r, dtype=float).tobytes() for r in task.train_frame[task.input_cols].values}
    return np.array([i for i, r in enumerate(np.asarray(X, dtype=float)) if r.tobytes() in keys], dtype=int)


class RGCFEnv:
    def __init__(self, task, max_steps=150, use_random_sampling=True,
                 n_grid=9, seed=0, train_mode=True, w_stag=0.10, value_source="quantile"):
        self.task = task
        self.max_steps = max_steps
        self.use_random_sampling = use_random_sampling
        self.rng = np.random.default_rng(seed)
        self.train_mode = train_mode      # stagnation penalty active only in training
        self.w_stag = w_stag

        # Reuse RGCF for the candidate values, actionability, and the reward.
        self.rgcf = RGCF(task, n_grid=n_grid, seed=seed)
        self.cols = task.input_cols
        self.n = len(self.cols)

        # flat (feature, value) action map; direction constraints enforced at apply time.
        # action_rel[a]: the value is a delta added to the current value (increment moves)
        from value_sources import base_pool, deltas
        self.action_map, self.action_rel = [], []
        for j in range(self.n):
            if not self.rgcf.actionable[j]:
                continue
            pool = base_pool(task, j, value_source, n_grid)
            rel = pool is None
            for v in (deltas(task, j, value_source) if rel else np.unique(np.asarray(pool, dtype=float))):
                self.action_map.append((j, float(v)))
                self.action_rel.append(rel)
        if not self.action_map:  # degenerate guard
            self.action_map.append((0, float(self.rgcf.values[0][0])))
            self.action_rel.append(False)
        self.action_space = spaces.Discrete(len(self.action_map))

        # ---- factual population (matches bridge.write_env_csv) --------------
        df = task.dataset_obj.data_frame_kurz
        self.tab_dataset = df[list(self.cols) + [task.output_col]].copy()
        self._data = self.tab_dataset.iloc[:, :-1].values.astype(float)

        # per-feature min-max scale for the observation (normalised features)
        self.lo = np.array([task.lower[c] for c in self.cols], dtype=float)
        self.hi = np.array([task.upper[c] for c in self.cols], dtype=float)
        self.span = np.where((self.hi - self.lo) > 1e-9, self.hi - self.lo, 1.0)

        # number of classes (for the one-hot target in the observation)
        probe = self.task.round_ints(self._data[0])
        self.n_classes = int(len(self.task.proba_row(probe)))

        # curriculum difficulty = confidence in the predicted class
        proba_all = self.task.black_box.predict_proba(self._data)
        self.difficulty = proba_all.max(axis=1)        # in [0.5, 1]; higher = harder
        # training episodes start only from training-split rows; test factuals are explained, never trained on
        self.train_pool = train_positions(task, self._data)
        self.pool = self.train_pool

        self.current_instance_idx = 0
        self.original_features = None
        self.modified_features = None
        self.original_prediction = None
        self.target = None
        self.steps_taken = 0
        self.done = False
        self._edited = set()           # features edited this episode (for stagnation)
        self._best_margin = 0.0        # best target-class prob reached this episode

        obs_dim = 2 * self.n + 2 + self.n_classes
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(obs_dim,), dtype=np.float32)

    def set_pool(self, indices):
        """Restrict training-time instance sampling to `indices` (curriculum), within the training rows."""
        pool = np.intersect1d(np.asarray(indices, dtype=int), self.train_pool)
        self.pool = pool if len(pool) else self.train_pool

    # ----------------------------------------------------------------------- #
    def _norm(self, x):
        return (np.asarray(x, dtype=float) - self.lo) / self.span

    def _get_observation(self):
        dist = self.task.mace_distance(self.original_features, self.modified_features)
        target_oh = np.zeros(self.n_classes, dtype=float)
        target_oh[self.target] = 1.0
        return np.concatenate([
            self._norm(self.original_features),
            self._norm(self.modified_features),
            [self.steps_taken / self.max_steps, float(dist)],
            target_oh,
        ]).astype(np.float32)

    def reset(self, instance_idx=None):
        if instance_idx is not None:
            self.current_instance_idx = instance_idx
        elif self.use_random_sampling:
            self.current_instance_idx = int(self.rng.choice(self.pool))
        x = self._data[self.current_instance_idx]
        self.original_features = self.task.round_ints(x)
        self.original_prediction = int(self.task.predict_row(self.original_features))
        self.target = 1 - self.original_prediction
        self.modified_features = self.original_features.copy()
        self.steps_taken = 0
        self.done = False
        self._edited = set()
        self._best_margin = float(self.task.proba_row(self.original_features)[self.target])
        return self._get_observation()

    def action_value(self, action, state):
        """(feature, absolute value) that `action` assigns from `state`."""
        j, v = self.action_map[int(action)]
        return (j, float(state[j]) + v) if self.action_rel[int(action)] else (j, v)

    def step(self, action):
        j, v = self.action_value(action, self.modified_features)
        d = self.rgcf.direction[j]
        # enforce actionability w.r.t. the factual; invalid direction = no-op
        ok = True
        if d == "inc" and v < self.original_features[j]:
            ok = False
        elif d == "dec" and v > self.original_features[j]:
            ok = False
        if ok:
            self.modified_features[j] = v
            self.modified_features = self.task.round_ints(self.modified_features)

        proba = self.task.proba_row(self.modified_features)
        pred = int(np.argmax(proba))
        counterfactual_found = pred == self.target
        self.steps_taken += 1
        self.done = counterfactual_found or (self.steps_taken >= self.max_steps)

        reward = float(self.rgcf.reward(self.original_features,
                                        self.modified_features, self.target))
        # stagnation penalty, training only
        margin = float(proba[self.target])
        improved = margin > self._best_margin + 1e-4
        if self.train_mode and ok and (j in self._edited) and not improved:
            reward -= self.w_stag
        self._edited.add(j)
        if improved:
            self._best_margin = margin

        dist = self.task.mace_distance(self.original_features, self.modified_features)
        info = {
            "counterfactual_found": counterfactual_found,
            "distance": float(dist),
            "modified_features": self.modified_features.copy(),
            "modified_prediction": pred,
            "margin": margin,
        }
        return self._get_observation(), reward, self.done, info

    # ---- GRPO trajectory interface (mirrors GRPOEnv) ----------------------- #
    def sample_group_trajectories(self, policy_fn, group_size=4, max_steps=None):
        import torch
        if max_steps is None:
            max_steps = self.max_steps
        trajectories = []
        self.reset()
        initial_idx = self.current_instance_idx
        for _ in range(group_size):
            self.reset(instance_idx=initial_idx)
            traj = {"states": [], "actions": [], "rewards": [], "log_probs": [],
                    "done": False, "total_reward": 0.0, "counterfactual_found": False}
            obs = self._get_observation()
            steps = 0
            info = {}
            while not self.done and steps < max_steps:
                try:
                    action, log_prob = policy_fn(obs)
                    action = action.item() if isinstance(action, torch.Tensor) else action
                    log_prob = log_prob.item() if isinstance(log_prob, torch.Tensor) else log_prob
                except Exception:
                    action = policy_fn(obs)
                    log_prob = 0.0
                traj["states"].append(obs.copy())
                traj["actions"].append(action)
                traj["log_probs"].append(log_prob)
                obs, reward, done, info = self.step(action)
                traj["rewards"].append(reward)
                traj["total_reward"] += reward
                if info["counterfactual_found"]:
                    traj["counterfactual_found"] = True
                    traj["distance"] = info["distance"]
                steps += 1
            traj["done"] = self.done
            traj["final_info"] = info
            trajectories.append(traj)
        return trajectories

    def compute_group_advantages(self, trajectories):
        total = [t["total_reward"] for t in trajectories]
        if not total:
            return []
        mean = float(np.mean(total))
        std = float(np.std(total)) if len(total) > 1 else 1.0
        if std < 1e-8:
            std = 1.0
        return [(r - mean) / std for r in total]
