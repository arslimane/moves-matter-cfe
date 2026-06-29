import time
import gym
from gym import spaces
import numpy as np
import pandas as pd
import torch
import logging
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Callable
from sklearn.neighbors import KDTree
from stable_baselines3.common.callbacks import BaseCallback

# Configure logging
logging.basicConfig(level=logging.INFO)


@dataclass
class RewardConfig:
    # weights for each counterfactual property (higher = more important)
    w_success: float = 100.0       # validity bonus when the prediction flips
    w_proximity: float = 10.0      # reward for staying close to the original
    w_sparsity: float = 10.0       # reward for changing few features
    w_plausibility: float = 5.0    # reward for staying near the data manifold
    w_confidence: float = 5.0      # reward for high P(target) after the flip
    w_progress: float = 10.0       # shaping reward used before the flip
    # normalisation scales (auto-computed by the env if left at None)
    max_distance: Optional[float] = None
    max_sparsity: Optional[float] = None
    max_plausibility: Optional[float] = None


class DatasetHandler:
    """Handles dataset loading and preprocessing."""

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        numpy_dataset: Optional[np.ndarray] = None,
        verbose: int = 1,
    ):
        """Initialize dataset handler with either a CSV file or numpy array."""
        self.logger = logging.getLogger(__name__)
        self.verbose = verbose
        self.tab_dataset = self._load_dataset(dataset_path, numpy_dataset)
        self.feature_order = list(self.tab_dataset.columns[:-1])

    def _load_dataset(
        self, dataset_path: Optional[str], numpy_dataset: Optional[np.ndarray]
    ) -> pd.DataFrame:
        """Load and clean dataset from path or numpy array."""
        if dataset_path is not None:
            dataset = pd.read_csv(dataset_path)
        elif numpy_dataset is not None:
            dataset = pd.DataFrame(numpy_dataset)
        else:
            raise ValueError(
                "Dataset must be provided through dataset_path or numpy_dataset"
            )

        original_len = len(dataset)
        dataset = dataset.dropna()
        if dropped_rows := original_len - len(dataset):
            self._log(
                f"Dropped {dropped_rows} rows with NaN values ({dropped_rows / original_len:.1%} of dataset)"
            )
        return dataset

    def get_con_cat_columns(self) -> Tuple[List[str], List[str]]:
        """Identify continuous and categorical columns in the dataset."""
        # Exclude the last column (assumed to be the label/target)
        feature_cols = list(self.tab_dataset.columns[:-1])
        continuous_columns = [
            col for col in feature_cols if self.tab_dataset[col].dtype != "O"
        ]
        categorical_columns = [
            col for col in feature_cols if self.tab_dataset[col].dtype == "O"
        ]
        return continuous_columns, categorical_columns

    def _log(self, message: str, level: str = "info") -> None:
        """Log messages based on verbosity level."""
        if self.verbose >= (1 if level == "info" else 2):
            getattr(self.logger, level)(message)


class PPOEnv(gym.Env):
    # Configuration Constants
    RANDOMISATION_THRESHOLD: int = 75
    INITIAL_TEMPERATURE: float = 0.05
    MAX_TEMPERATURE: float = 5.0

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        numpy_dataset: Optional[np.ndarray] = None,
        model=None,
        distance_metric: Optional[Callable] = None,
        label_encoders: Optional[Dict] = None,
        scaler=None,
        constraints: Optional[Dict[str, str]] = None,
        use_random_sampling: bool = True,
        max_steps: int = 100,
        verbose: int = 1,
        categorical_feature_ratio_change: int = 0,
        nemurical_feature_ratio_change: int = 0,
        number_calls: int = 0,
        reward_config: Optional[RewardConfig] = None,
    ):
        """Initialize the PPO environment for counterfactual generation."""
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.verbose = verbose
        self.categorical_feature_ratio_change = categorical_feature_ratio_change
        self.nemurical_feature_ratio_change = nemurical_feature_ratio_change
        self.number_calls = number_calls

        # Initialize dataset
        self.dataset_handler = DatasetHandler(dataset_path, numpy_dataset, verbose)
        self.tab_dataset = self.dataset_handler.tab_dataset
        self.feature_order = self.dataset_handler.feature_order

        # Initialize attributes
        self.model = model
        # Only keep label encoders for columns in feature_order
        if label_encoders:
            self.label_encoders = {
                col: enc
                for col, enc in label_encoders.items()
                if col in self.feature_order
            }
        else:
            self.label_encoders = {}
        self.scaler = scaler
        self.constraints = constraints or {}
        self.use_random_sampling = use_random_sampling
        self.distance = distance_metric or self.calculate_distance

        # Feature categorization
        self.continuous_columns, self.categorical_columns = (
            self.dataset_handler.get_con_cat_columns()
        )
        self.categorical_indices = [
            self.feature_order.index(col) for col in self.categorical_columns
        ]
        self.categorical_metadata = self.generate_cats_ids()

        # Validate inputs
        assert model is not None, "Classification model must be provided"
        assert callable(getattr(model, "__call__", None)), "Model must be callable"

        # Reward configuration (weights + normalisation scales)
        self.reward_config = reward_config if reward_config is not None else RewardConfig()
        self._init_reward_normalisation()

        # Define action and observation spaces
        self.action_names = self.define_action_space()
        self.action_space = spaces.Discrete(len(self.action_names))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.feature_order) * 2 + 4,),
            dtype=np.float32,
        )

        # State tracking
        self.current_instance_idx = None
        self.original_features = None
        self.modified_features = None
        self.original_encoded = None
        self.modified_encoded = None
        self.steps_taken = 0
        self.max_steps = max_steps
        self.done = False
        self._obs_space_updated = False

    def _log(self, message: str, level: str = "info") -> None:
        """Log messages based on verbosity level."""
        if self.verbose >= (1 if level == "info" else 2):
            getattr(self.logger, level)(message)

    # Dataset and Feature Handling
    def generate_cats_ids(
        self,
        dataset: Optional[pd.DataFrame] = None,
        categorical_columns: Optional[List[str]] = None,
    ) -> List[Tuple[int, int, np.ndarray]]:
        """Generate metadata for categorical features."""
        dataset = dataset or self.tab_dataset
        categorical_columns = categorical_columns or self.categorical_columns
        cat_metadata = []
        cat_maps = {}
        for index, key in enumerate(self.feature_order):
            if key in categorical_columns:
                unique_vals = pd.unique(dataset[key])
                cat_metadata.append((index, len(unique_vals), unique_vals))
                cat_maps[key] = {val: i for i, val in enumerate(unique_vals)}
        self.cat_maps = cat_maps
        return cat_metadata

    # Action Space and Application
    def define_action_space(self) -> List[str]:
        """Define the action space based on features and constraints."""
        action_space = []
        for column in self.feature_order:
            constraint = self.constraints.get(column, None)
            if constraint == "fixed":
                continue
            if column in self.categorical_columns:
                if constraint in [None, "change"]:
                    action_space.append(f"change_{column}")
            else:
                if constraint == "increase":
                    action_space.append(f"increase_{column}")
                elif constraint == "decrease":
                    action_space.append(f"decrease_{column}")
                elif constraint is None:
                    action_space.append(f"increase_{column}")
                    action_space.append(f"decrease_{column}")
        self._log(
            f"Defined action space with {len(action_space)} actions: {action_space}"
        )
        return action_space

    def apply_action(self, action_idx: int) -> np.ndarray:
        """Apply the selected action to modify features."""
        action_name = self._action_idx_to_name(action_idx)
        modified_features = self.modified_features.copy()
        try:
            action_type, feature_name = self._parse_action(action_name)
            # need to add here a counter to count the nuber of time that we suggest to chnage a categorcal feature
            # compute also the nuber of time that we caall this method
            feature_index = self.feature_order.index(feature_name)
            self.number_calls += 1
            if action_type == "change":
                self.categorical_feature_ratio_change += 1
                modified_features = self._apply_categorical_action(
                    feature_index, modified_features
                )
            elif action_type in ["increase", "decrease"]:
                self.nemurical_feature_ratio_change += 1
                modified_features = self._apply_continuous_action(
                    feature_index, action_type, modified_features
                )
        except Exception as e:
            self._log(f"Error applying action {action_name}: {e}", level="error")
        return modified_features

    def _parse_action(self, action_name: str) -> Tuple[str, str]:
        """Parse action name into type and feature name."""
        parts = action_name.split("_", 1)
        return parts[0], parts[1]

    def _apply_categorical_action(
        self, feature_index: int, modified_features: np.ndarray
    ) -> np.ndarray:
        """Apply a categorical action to change a feature's value."""
        for idx, ncat, cat_values in self.categorical_metadata:
            if idx == feature_index and ncat > 1:
                current_value = modified_features[feature_index]
                available_values = [val for val in cat_values if val != current_value]
                if available_values:
                    filtered = self.tab_dataset.iloc[:, feature_index][
                        self.tab_dataset.iloc[:, feature_index] != current_value
                    ].index
                    feature_matrix = self.tab_dataset.iloc[filtered][0:50][
                        [
                            c
                            for c in self.tab_dataset.columns
                            if c not in ["irradiat", "y", "income", "Outcome"]
                        ]
                    ].to_numpy()
                    distances = [
                        self.calculate_distance(fm, modified_features)
                        for fm in feature_matrix
                    ]
                    closest_idx = np.array(distances).argmin()
                    modified_features[feature_index] = feature_matrix[closest_idx][
                        feature_index
                    ]

                    # modified_features[feature_index] = np.random.choice(available_values)
        return modified_features

    def _apply_continuous_action(
        self, feature_index: int, action_type: str, modified_features: np.ndarray
    ) -> np.ndarray:
        """Apply a continuous action to increase or decrease a feature's value."""
        current_value = modified_features[feature_index]
        progress = self.steps_taken / self.max_steps
        step_size = (
            np.random.uniform(0.05, 0.25) * (1 - progress)
            + np.random.uniform(0.05, 0.15) * progress
        )

        if action_type == "increase":
            max_value = self.tab_dataset.iloc[:, feature_index].max()
            calculated_value = current_value * (1 + step_size)
            if self.tab_dataset.iloc[:, feature_index].dtype in [
                np.int64,
                np.int32,
                int,
            ]:
                calculated_value = int(calculated_value)
            new_value = min(calculated_value, max_value)
        else:
            min_value = self.tab_dataset.iloc[:, feature_index].min()
            calculated_value = current_value * (1 - step_size)
            if self.tab_dataset.iloc[:, feature_index].dtype in [
                np.int64,
                np.int32,
                int,
            ]:
                calculated_value = int(calculated_value)
            new_value = max(calculated_value, min_value)
        modified_features[feature_index] = new_value
        return modified_features

    def _action_idx_to_name(self, action_idx: int) -> str:
        """Convert action index to action name."""
        return self.action_names[action_idx]

    # Observation and Reward
    def reset(self) -> np.ndarray:
        """Reset the environment for a new episode."""
        if self.use_random_sampling:
            self.current_instance_idx = np.random.randint(0, len(self.tab_dataset))
        else:
            if (
                self.current_instance_idx is None
                or self.current_instance_idx < 0
                or self.current_instance_idx >= len(self.tab_dataset)
            ):
                raise ValueError(
                    f"Invalid current_instance_idx: {self.current_instance_idx}"
                )

        self.original_features = self.tab_dataset.iloc[
            self.current_instance_idx
        ].values[:-1]
        self.modified_features = self.original_features.copy()
        self.original_encoded = self.encode_features(self.original_features)
        self.modified_encoded = self.encode_features(self.modified_features)
        self.original_prediction = self.generate_prediction(
            self.model, self.original_features
        )

        if not hasattr(self, "model_output_dim"):
            self.model_output_dim = self._compute_model_output_dim()

        if not self._obs_space_updated:
            full_obs_dim = len(self._get_observation())
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(full_obs_dim,), dtype=np.float32
            )
            self._obs_space_updated = True

        self.steps_taken = 0
        self.done = False
        return self._get_observation()

    def _compute_model_output_dim(self) -> int:
        """Compute the output dimension of the model."""
        test_features = self.encode_features(self.original_features)
        with torch.no_grad():
            output = self.model(
                torch.tensor(test_features, dtype=torch.float32).unsqueeze(0)
            )
        return output.shape[-1]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment."""
        self.steps_taken += 1
        temperature = self._compute_temperature()
        action_probs = self.get_action_probs(action, temperature)
        action = np.random.choice(self.action_space.n, p=action_probs) # Sample action based on modified probabilities even if input action is given by PPO there is still probabilisticity of selecting another action
        self.modified_features = self.apply_action(action)
        modified_prediction = self.generate_prediction(
            self.model, self.modified_features
        )
        counterfactual_found = modified_prediction != self.original_prediction
        self.done = counterfactual_found or (self.steps_taken >= self.max_steps)
        distance = self.calculate_distance(
            self.original_features, self.modified_features
        )
        reward = self.calculate_reward(counterfactual_found)
        observation = self._get_observation()
        info = {
            "distance": distance,
            "counterfactual_found": counterfactual_found,
            "original_prediction": self.original_prediction,
            "modified_prediction": modified_prediction,
            "steps_taken": self.steps_taken,
            "modified_features": self.modified_features,
            "action_taken": self._action_idx_to_name(action),
        }
        return observation, reward, self.done, info

    def _compute_temperature(self) -> float:
        """Compute temperature for action randomization."""
        if self.steps_taken < self.RANDOMISATION_THRESHOLD:
            return self.INITIAL_TEMPERATURE
        progress = (self.steps_taken - self.RANDOMISATION_THRESHOLD) / (
            self.max_steps - self.RANDOMISATION_THRESHOLD
        )
        return (
            self.INITIAL_TEMPERATURE
            + (self.MAX_TEMPERATURE - self.INITIAL_TEMPERATURE) * progress
        )

    def get_action_probs(self, action: int, temperature: float) -> np.ndarray:
        """Compute action probabilities with temperature-based randomization."""
        probs = np.ones(self.action_space.n) / self.action_space.n
        probs[action] += 1.0
        probs = np.exp(np.log(probs + 1e-10) / temperature)
        return probs / (np.sum(probs) + 1e-10)

    def _get_observation(self) -> np.ndarray:
        """Create observation vector from current state."""
        distance = self.calculate_distance(
            self.original_features, self.modified_features
        )
        steps_normalized = self.steps_taken / self.max_steps
        self.sample_distance = distance
        target_vector = np.zeros(self.model_output_dim, dtype=np.float32)
        target_vector[self.original_prediction] = 1.0
        observation = np.concatenate(
            [
                self.original_encoded,
                self.modified_encoded,
                [steps_normalized, self.sample_distance],
                target_vector,
            ]
        ).astype(np.float32)
        return np.nan_to_num(observation, nan=0.0)

    def calculate_distance(
        self, original_features: np.ndarray, modified_features: np.ndarray
    ) -> float:
        """Calculate L1 (Manhattan) distance between original and modified features."""
        dist = 0
        for i, (orig, mod) in enumerate(zip(original_features, modified_features)):
            dist += (
                float(orig != mod) if i in self.categorical_indices else abs(orig - mod)
            )
        return dist
    
    def _init_reward_normalisation(self) -> None:
        # precompute KDTree + per-term scales so the reward terms are comparable across datasets
        rc = self.reward_config
        n_features = len(self.feature_order)

        # max possible L1 distance (decoded space): range per continuous + 1 per categorical
        if rc.max_distance is None:
            total = 0.0
            for i, col in enumerate(self.feature_order):
                if i in self.categorical_indices:
                    total += 1.0
                else:
                    col_vals = self.tab_dataset[col]
                    total += float(col_vals.max() - col_vals.min())
            rc.max_distance = max(total, 1e-6)

        if rc.max_sparsity is None:
            rc.max_sparsity = float(n_features)

        # KDTree over the encoded dataset for cheap nearest-neighbour plausibility queries
        encoded_rows = []
        for i in range(len(self.tab_dataset)):
            encoded_rows.append(self.encode_features(self.tab_dataset.iloc[i].values[:-1]))
        self._encoded_dataset = np.stack(encoded_rows).astype(np.float32)
        self._kdtree = KDTree(self._encoded_dataset)

        # plausibility scale: 95th percentile of nearest-(non-self)-neighbour distance
        if rc.max_plausibility is None:
            d, _ = self._kdtree.query(self._encoded_dataset, k=2)
            rc.max_plausibility = max(float(np.percentile(d[:, 1], 95)), 1e-6)

    def plausibility(self, features: np.ndarray) -> float:
        # L2 distance in encoded space to the nearest real instance
        enc = self.encode_features(features).reshape(1, -1).astype(np.float32)
        d, _ = self._kdtree.query(enc, k=1)
        return float(d[0, 0])

    def calculate_reward(self, counterfactual_found: bool) -> float:
        # parameterised reward: validity (largest) > proximity ~ sparsity > plausibility ~ confidence
        rc = self.reward_config
        features_encoded = self.encode_features(self.modified_features)
        features_tensor = torch.tensor(features_encoded, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(features_tensor), dim=-1).squeeze().numpy()

        target_class = 1 - self.original_prediction
        if counterfactual_found:
            distance = self.calculate_distance(self.original_features, self.modified_features)
            n_changed = sum(1 for o, m in zip(self.original_features, self.modified_features) if o != m)
            plaus = self.plausibility(self.modified_features)

            prox_term = max(0.0, 1.0 - distance / rc.max_distance)
            spars_term = max(0.0, 1.0 - n_changed / rc.max_sparsity)
            plaus_term = max(0.0, 1.0 - plaus / rc.max_plausibility)
            conf_term = float(probs[target_class])
            return (rc.w_success
                    + rc.w_proximity * prox_term
                    + rc.w_sparsity * spars_term
                    + rc.w_plausibility * plaus_term
                    + rc.w_confidence * conf_term)

        # pre-flip shaping: encourage reducing P(original) / increasing P(target)
        confidence_reduction = 1.0 - float(probs[self.original_prediction])
        target_confidence = float(probs[target_class])
        return rc.w_progress * confidence_reduction + rc.w_confidence * target_confidence

    def encode_features(self, features: np.ndarray) -> np.ndarray:
        """Encode features using label encoders and scaler."""
        X = np.array(features, dtype=object).reshape(1, -1)
        for i, col in enumerate(self.feature_order):
            if col in self.label_encoders:
                encoder = self.label_encoders[col]
                val = str(X[0, i])
                X[0, i] = encoder.transform([val])[0] if val in encoder.classes_ else 0
        if self.scaler:
            X = self.scaler.transform(X)
        return X.flatten().astype(np.float32)

    def generate_prediction(self, model, features: np.ndarray) -> int:
        """Generate a prediction for the given features."""
        try:
            features_encoded = self.encode_features(features)
            features_tensor = torch.tensor(
                features_encoded, dtype=torch.float32
            ).unsqueeze(0)
            with torch.no_grad():
                logits = model(features_tensor)
                probs = torch.softmax(logits, dim=-1).squeeze().numpy()
            return np.argmax(probs)
        except Exception as e:
            self._log(f"Error in generate_prediction: {e}", level="error")
            return 0 


class PPOMonitorCallback(BaseCallback):
    """Custom callback for monitoring PPO training progress."""

    def __init__(
        self,
        eval_env=None,
        eval_freq: int = 1000,
        n_eval_episodes: int = 5,
        verbose: int = 1,
    ):
        """Initialize the PPO monitor callback."""
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_mean_reward = -np.inf
        self.last_eval_time = time.time()
        self.counterfactuals_found = 0
        self.total_episodes = 0
        self.success_rate = 0.0
        self._logger = logging.getLogger(__name__)

    def _on_step(self) -> bool:
        """Callback executed at each training step."""
        if self.n_calls % self.eval_freq == 0:
            current_time = time.time()
            fps = self.eval_freq / (current_time - self.last_eval_time)
            self.last_eval_time = current_time
            if self.verbose > 1:
                self._logger.debug(f"Steps: {self.n_calls}, FPS: {fps:.2f}")
                self._logger.debug(f"Current success rate: {self.success_rate:.2%}")
        return True
