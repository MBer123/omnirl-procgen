import numpy as np
import torch
from torch.distributions import Categorical

from framework.networks import ImpalaCNN
from omnirl.algorithms.base import BasePolicy


class Policy(BasePolicy):
    """
    PPO policy used for local inference.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the actor network.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        state_dim: tuple[int, int, int],
        action_dim: int,
        is_continuous: bool = False,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        network_kwargs: dict | None = None,
        device: str = "cpu",
    ):
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")
        self.is_continuous = is_continuous
        self.version = -1

        network_kwargs = dict(network_kwargs or {})
        model = ImpalaCNN(
            state_dim=state_dim,
            action_dim=action_dim,
            **network_kwargs,
        )

        self.model = model.to(self.device)
        self.model.eval()

    def set_weights(self, weights, version=None):
        """Load external network weights into the actor network."""
        self.model.load_state_dict(weights)
        if version is not None:
            self.version = version

    @torch.no_grad()
    def choose_action(self, observations, hidden_states=None):
        """Select deterministic actions for a batch of observations."""
        observations = np.asarray(observations, dtype=np.float32)
        state = torch.as_tensor(observations, device=self.device)
        action_logits = self.model.forward_actor(state)
        action = torch.argmax(action_logits, dim=-1)
        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}

    @torch.no_grad()
    def sample_action(self, observations, hidden_states=None):
        """Sample actions and log probabilities for a batch of observations."""
        observations = np.asarray(observations, dtype=np.float32)
        state = torch.as_tensor(observations, device=self.device)

        action_logits = self.model.forward_actor(state)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action).cpu().numpy()
        action = action.cpu().numpy()

        return {
            "action": action,
            "env_action": action,
            "hidden_states": hidden_states,
            "extra_data": {"log_probs": log_prob},
        }
