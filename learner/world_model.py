"""Neural world model: predicts next state given current state and action.

Architecture: MLP with residual connection (delta prediction).
~232K parameters, ~0.9MB at float32.
"""

import torch
import torch.nn as nn

from config import STATE_DIM, ACTION_DIM, HIDDEN_DIM


class WorldModelNet(nn.Module):
    """Predicts next state given current state and action.

    The model predicts a DELTA, not the absolute next state.
    This exploits the fact that most of the state doesn't change
    between timesteps (e.g., a ball falling only changes 3 of 768 values).

    Input: concat(state_encoding, action_encoding) = 768 + 16 = 784
    Output: state_encoding = 768 (predicted next state)
    """

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        input_dim = state_dim + action_dim  # 784

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),    # 784 -> 128
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),   # 128 -> 128
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),   # 128 -> 128
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),    # 128 -> 768
        )

        self.state_dim = state_dim

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        delta = self.net(x)
        return state + delta  # residual prediction

    def predict_trajectory(self, initial_state: torch.Tensor,
                            actions: torch.Tensor) -> list:
        """Predict a sequence of states from initial state and action sequence.

        Args:
            initial_state: (STATE_DIM,) tensor
            actions: (n_steps, ACTION_DIM) tensor

        Returns:
            List of (STATE_DIM,) predicted state tensors
        """
        states = [initial_state]
        current = initial_state
        with torch.no_grad():
            for t in range(actions.shape[0]):
                current = self.forward(current.unsqueeze(0),
                                       actions[t].unsqueeze(0)).squeeze(0)
                states.append(current)
        return states

    @staticmethod
    def load(path: str) -> 'WorldModelNet':
        model = WorldModelNet()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval()
        return model

    def save(self, path: str):
        torch.save(self.state_dict(), path)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
