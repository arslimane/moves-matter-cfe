import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Tuple, Optional


class CounterfactualPolicy(ActorCriticPolicy):
    """Custom policy designed specifically for counterfactual explanation generation."""
    
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule,
        net_arch: Optional[Dict] = None,
        activation_fn=nn.ReLU,
        env_info: Optional[Dict] = None,
        *args,
        **kwargs
    ):
        self.env_info = env_info or {}
        
        # Extract environment information
        self.feature_order = self.env_info.get('feature_order', [])
        self.continuous_columns = self.env_info.get('continuous_columns', [])
        self.categorical_columns = self.env_info.get('categorical_columns', [])
        self.constraints = self.env_info.get('constraints', {})
        self.action_names = self.env_info.get('action_names', [])
        
        # Default architecture if not provided
        if net_arch is None:
            net_arch = dict(
                pi=[256, 128, 64],
                vf=[256, 128, 64]
            )
        
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            *args,
            **kwargs
        )
    
    def _build_mlp_extractor(self) -> None:
        """Build custom feature extractor for counterfactual generation."""
        self.mlp_extractor = CounterfactualNetworkExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            env_info=self.env_info,
            device=self.device
        )
    
    def forward(self, obs: th.Tensor, deterministic: bool = False):
        """Forward pass with action masking."""
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features, obs)
        
        action_logits = self.action_net(latent_pi)
        
        # Apply action masking
        action_mask = self._compute_action_mask(obs)
        masked_logits = action_logits.clone()
        masked_logits[~action_mask] = -1e8
        
        values = self.value_net(latent_vf)
        
        # Create distribution directly from masked logits
        distribution = CategoricalDistribution(self.action_space.n)
        distribution = distribution.proba_distribution(action_logits=masked_logits)
        
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        
        return actions, values, log_prob
    
    def _compute_action_mask(self, obs: th.Tensor) -> th.Tensor:
        """Compute which actions are valid based on constraints."""
        batch_size = obs.shape[0]
        n_actions = self.action_space.n
        mask = th.ones((batch_size, n_actions), dtype=th.bool, device=self.device)
        
        if not self.action_names or not self.feature_order:
            return mask
        
        # For each action, check if it's valid
        for action_idx, action_name in enumerate(self.action_names):
            parts = action_name.split('_', 1)
            if len(parts) != 2:
                continue
                
            action_type, feature_name = parts[0], parts[1]
            
            if feature_name not in self.feature_order:
                continue
            
            constraint = self.constraints.get(feature_name, None)
            
            # Fixed features cannot be modified
            if constraint == "fixed":
                mask[:, action_idx] = False
        
        return mask
    
    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        """Evaluate actions with proper masking for training."""
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features, obs)
        
        action_logits = self.action_net(latent_pi)
        
        action_mask = self._compute_action_mask(obs)
        masked_logits = action_logits.clone()
        masked_logits[~action_mask] = -1e8
        
        # Create distribution directly from masked logits
        distribution = CategoricalDistribution(self.action_space.n)
        distribution = distribution.proba_distribution(action_logits=masked_logits)
        
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        
        values = self.value_net(latent_vf)
        
        return values, log_prob, entropy
    
    def predict_values(self, obs: th.Tensor) -> th.Tensor:
        """Predict state values."""
        features = self.extract_features(obs)
        _, latent_vf = self.mlp_extractor(features, obs)
        return self.value_net(latent_vf)


class CounterfactualNetworkExtractor(nn.Module):

    
    def __init__(
        self,
        feature_dim: int,
        net_arch: Dict,
        activation_fn,
        env_info: Dict,
        device
    ):
        super().__init__()
        self.device = device
        self.env_info = env_info
        
        # Get feature information
        feature_order = env_info.get('feature_order', [])
        continuous_columns = env_info.get('continuous_columns', [])
        categorical_columns = env_info.get('categorical_columns', [])
        
        n_features = len(feature_order)
        
        continuous_indices = [
            i for i, col in enumerate(feature_order) 
            if col in continuous_columns
        ]
        categorical_indices = [
            i for i, col in enumerate(feature_order) 
            if col in categorical_columns
        ]
        
        self.n_features = n_features
        self.has_continuous = len(continuous_indices) > 0
        self.has_categorical = len(categorical_indices) > 0
        
        self.feature_encoder = nn.Sequential(
            nn.Linear(n_features * 2, 256),
            activation_fn(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            activation_fn(),
            nn.LayerNorm(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            activation_fn()
        )
        
        # === STEP 2: CHANGE TRACKING ===
        self.change_tracker = nn.Sequential(
            nn.Linear(n_features, 32),
            activation_fn(),
            nn.Linear(32, 16)
        )
        
        # === STEP 3: CONTEXT ENCODING ===
        self.context_encoder = nn.Sequential(
            nn.Linear(2, 16),  # steps_normalized + distance
            activation_fn()
        )
        
        # === STEP 4: ATTENTION MECHANISM ===
        combined_dim = 64 + 16 + 16  # feature_encoding + change + context
        self.attention = FeatureAttention(combined_dim, num_heads=4)
        
        # === STEP 5: POLICY NETWORK ===
        policy_layers = []
        last_dim = combined_dim
        for layer_size in net_arch['pi']:
            policy_layers.extend([
                nn.Linear(last_dim, layer_size),
                activation_fn(),
                nn.LayerNorm(layer_size),
                nn.Dropout(0.1)
            ])
            last_dim = layer_size
        
        self.policy_net = nn.Sequential(*policy_layers)
        self.latent_dim_pi = last_dim
        
        # === STEP 6: VALUE NETWORK ===
        value_layers = []
        last_dim = combined_dim
        for layer_size in net_arch['vf']:
            value_layers.extend([
                nn.Linear(last_dim, layer_size),
                activation_fn(),
                nn.LayerNorm(layer_size),
                nn.Dropout(0.1)
            ])
            last_dim = layer_size
        
        self.value_net = nn.Sequential(*value_layers)
        self.latent_dim_vf = last_dim
    
    def _process_features(self, obs: th.Tensor) -> th.Tensor:
        """Process observation into attended features."""
        batch_size = obs.shape[0]
        n_features = self.n_features
        
        # === EXTRACT COMPONENTS FROM OBSERVATION ===
        original_features = obs[:, :n_features]
        modified_features = obs[:, n_features:2*n_features]
        steps_and_distance = obs[:, 2*n_features:2*n_features+2]
        
        # === STEP 1: ENCODE FEATURES (UNIFIED) ===
        features_combined = th.cat([original_features, modified_features], dim=-1)
        encoded_features = self.feature_encoder(features_combined)
        
        # === STEP 2: TRACK CHANGES ===
        changes = (modified_features - original_features).abs()
        change_encoding = self.change_tracker(changes)
        
        # === STEP 3: ENCODE CONTEXT ===
        context_encoding = self.context_encoder(steps_and_distance)
        
        # === STEP 4: COMBINE ALL ENCODINGS ===
        combined_encoding = th.cat([
            encoded_features,
            change_encoding,
            context_encoding
        ], dim=-1)
        
        # === STEP 5: APPLY ATTENTION ===
        attended_features = self.attention(combined_encoding)
        
        return attended_features
    
    def forward(self, features: th.Tensor, obs: th.Tensor):
        """Process observation through feature-aware network."""
        attended_features = self._process_features(obs)
        
        # === STEP 6: GENERATE OUTPUTS ===
        latent_pi = self.policy_net(attended_features)
        latent_vf = self.value_net(attended_features)
        
        return latent_pi, latent_vf
    
    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        """Process observation for policy network only."""
        attended_features = self._process_features(features)
        latent_pi = self.policy_net(attended_features)
        return latent_pi
    
    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        """Process observation for value network only."""
        attended_features = self._process_features(features)
        latent_vf = self.value_net(attended_features)
        return latent_vf


class FeatureAttention(nn.Module):
    """Multi-head attention for learning feature importance."""
    
    def __init__(self, feature_dim: int, num_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
        self.layer_norm = nn.LayerNorm(feature_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim)
        )
        self.layer_norm2 = nn.LayerNorm(feature_dim)
    
    def forward(self, x: th.Tensor) -> th.Tensor:
        # Add sequence dimension
        x = x.unsqueeze(1)  # [batch, 1, feature_dim]
        
        # Self-attention with residual
        attended, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attended)
        
        # Feed-forward with residual
        ff_out = self.feed_forward(x)
        x = self.layer_norm2(x + ff_out)
        
        # Remove sequence dimension
        return x.squeeze(1)


# === UTILITY FUNCTION ===
def create_counterfactual_policy_model(env, config):
    """Helper function to create PPO with custom counterfactual policy."""
    from stable_baselines3 import PPO
    
    env_info = {
        'feature_order': env.feature_order,
        'continuous_columns': env.continuous_columns,
        'categorical_columns': env.categorical_columns,
        'constraints': env.constraints,
        'action_names': env.action_names
    }
    
    model = PPO(
        policy=CounterfactualPolicy,
        env=env,
        learning_rate=config.LEARNING_RATE_NEW,
        n_steps=config.N_STEPS,
        batch_size=config.BATCH_SIZE,
        n_epochs=config.N_EPOCHS,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_range=config.CLIP_RANGE,
        clip_range_vf=None,
        ent_coef=config.ENT_COEF,
        vf_coef=config.VF_COEF,
        max_grad_norm=config.MAX_GRAD_NORM,
        verbose=1,
        policy_kwargs={
            'net_arch': dict(pi=[256, 128, 64], vf=[256, 128, 64]),
            'activation_fn': nn.ReLU,
            'env_info': env_info
        }
    )
    
    return model