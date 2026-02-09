"""Tests for mind model architecture."""

import torch
import pytest
from learner.mind_model import MindModelNet
from learner.world_model import count_parameters


def test_mind_model_param_count():
    """Mind model should have ~135K parameters."""
    model = MindModelNet()
    params = count_parameters(model)
    assert 100_000 < params < 200_000


def test_mind_model_forward():
    """Mind model forward pass should produce correct shapes."""
    model = MindModelNet()
    obs_seq = torch.randn(4, 20, 768)
    output = model(obs_seq)
    assert output.shape == (4, 20, 3)
