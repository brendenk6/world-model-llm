"""Mind model: predicts what an agent believes about object positions
given their observation history.

Architecture: ObservationEncoder -> GRU -> BeliefHead
~135K parameters, ~0.5MB at float32.
"""

import torch
import torch.nn as nn

from config import STATE_DIM, MIND_EMBED_DIM, MIND_HIDDEN_DIM, MAX_OBJECTS


class ObservationEncoder(nn.Module):
    """Encodes a single observation into a fixed-size vector."""

    def __init__(self, obs_dim: int = STATE_DIM, embed_dim: int = MIND_EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class HistoryEncoder(nn.Module):
    """Encodes a sequence of observations into a belief embedding using GRU.
    O(n) complexity vs O(n^2) for Transformer."""

    def __init__(self, embed_dim: int = MIND_EMBED_DIM,
                 hidden_dim: int = MIND_HIDDEN_DIM):
        super().__init__()
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, obs_sequence: torch.Tensor) -> torch.Tensor:
        """Args: obs_sequence: (batch, seq_len, embed_dim)
        Returns: (batch, hidden_dim)"""
        _, hidden = self.gru(obs_sequence)
        return hidden.squeeze(0)  # (batch, hidden_dim)


class MindModelNet(nn.Module):
    """Predicts what an agent believes about object positions given
    their observation history.

    Input: (batch, seq_len, STATE_DIM) - sequence of observations
    Output: (batch, MAX_OBJECTS, 3) - believed positions for each object
    """

    def __init__(self, obs_dim: int = STATE_DIM, embed_dim: int = MIND_EMBED_DIM,
                 hidden_dim: int = MIND_HIDDEN_DIM, n_objects: int = MAX_OBJECTS,
                 output_dim: int = 3):
        super().__init__()
        self.obs_encoder = ObservationEncoder(obs_dim, embed_dim)
        self.history_encoder = HistoryEncoder(embed_dim, hidden_dim)
        self.belief_head = nn.Linear(hidden_dim, n_objects * output_dim)
        self.n_objects = n_objects
        self.output_dim = output_dim

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """Args: obs_history: (batch, seq_len, obs_dim)
        Returns: (batch, n_objects, 3)"""
        batch, seq_len, _ = obs_history.shape

        # Encode each observation
        flat = obs_history.reshape(batch * seq_len, -1)
        embedded = self.obs_encoder(flat).reshape(batch, seq_len, -1)

        # Encode the sequence
        belief = self.history_encoder(embedded)

        # Predict believed positions
        positions = self.belief_head(belief)
        return positions.reshape(batch, self.n_objects, self.output_dim)

    @staticmethod
    def load(path: str) -> 'MindModelNet':
        model = MindModelNet()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval()
        return model

    def save(self, path: str):
        torch.save(self.state_dict(), path)
