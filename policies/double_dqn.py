# Double-DQN: thin subclass of SB3 DQN that decouples action selection (online net)
# from target value evaluation (target net) when computing the TD target.
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN


class DoubleDQN(DQN):
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # one Double-DQN gradient update: target uses online's argmax + target net's Q
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env)

            with th.no_grad():
                # Double-DQN: a* = argmax_a Q_online(s', a); target = Q_target(s', a*)
                next_actions = self.q_net(replay_data.next_observations).argmax(
                    dim=1, keepdim=True)
                next_q_target = self.q_net_target(replay_data.next_observations)
                next_q_values = th.gather(next_q_target, dim=1, index=next_actions)
                next_q_values = next_q_values.reshape(-1, 1)
                target_q_values = (replay_data.rewards
                                   + (1 - replay_data.dones) * self.gamma * next_q_values)

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1,
                                         index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            losses.append(loss.item())

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))
