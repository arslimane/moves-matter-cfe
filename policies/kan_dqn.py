# FastKAN-based Q-network for SB3 DQN (and Double-DQN).
# Replaces the default MLP Q-network with a FastKAN of the same in/out shape.
import torch.nn as nn
from fastkan import FastKAN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class KANQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # swap the MLP Q-network for a FastKAN with the same layer sizes
        action_dim = int(self.action_space.n)
        layers = [self.features_dim] + list(self.net_arch) + [action_dim]
        self.q_net = FastKAN(layers)


class KANDQNPolicy(DQNPolicy):
    # DQN policy whose Q-net is a FastKAN
    def make_q_net(self) -> KANQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return KANQNetwork(**net_args).to(self.device)
