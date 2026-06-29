# FastKAN-based feature networks for SB3 ActorCriticPolicy (PPO-Standard, A2C).
# Replaces the default MLP extractor's Linear+activation stacks with FastKAN.
from typing import Dict, List, Union

import torch.nn as nn
from fastkan import FastKAN
from stable_baselines3.common.policies import ActorCriticPolicy


class KANMlpExtractor(nn.Module):
    # drop-in replacement for SB3's MlpExtractor where policy_net + value_net are FastKAN
    def __init__(self, feature_dim, net_arch, activation_fn=None, device="auto"):
        super().__init__()
        if isinstance(net_arch, dict):
            pi_layers = list(net_arch.get("pi", [64, 64]))
            vf_layers = list(net_arch.get("vf", [64, 64]))
        else:
            pi_layers = vf_layers = list(net_arch) or [64, 64]
        self.policy_net = FastKAN([feature_dim] + pi_layers)
        self.value_net = FastKAN([feature_dim] + vf_layers)
        self.latent_dim_pi = pi_layers[-1]
        self.latent_dim_vf = vf_layers[-1]

    def forward(self, features):
        return self.policy_net(features), self.value_net(features)

    def forward_actor(self, features):
        return self.policy_net(features)

    def forward_critic(self, features):
        return self.value_net(features)


class KANActorCriticPolicy(ActorCriticPolicy):
    # ActorCriticPolicy whose actor and critic backbones use FastKAN instead of MLP
    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = KANMlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )
