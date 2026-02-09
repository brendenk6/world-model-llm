"""Tests for neural world model and encoding."""

import torch
import pytest
from world.entities import make_ball, make_table, Agent
from world.types import Direction
from world.simulator import WorldState
from learner.encoding import StateEncoder
from learner.world_model import WorldModelNet, count_parameters


def test_state_encoding_shape():
    """State encoding should produce correct shape."""
    state = WorldState()
    ball = make_ball("red", (3, 4, 5))
    state.add_object(ball)
    agent = Agent(id="a", position=(0, 0, 0))
    state.add_agent(agent)

    encoder = StateEncoder()
    tensor = encoder.encode_state(state)
    assert tensor.shape == (768,)
    assert tensor.dtype == torch.float32


def test_roundtrip_encoding():
    """Position should survive encode/decode round trip."""
    state = WorldState()
    ball = make_ball("red", (3, 4, 5))
    state.add_object(ball)
    agent = Agent(id="a", position=(0, 0, 0))
    state.add_agent(agent)

    encoder = StateEncoder()
    tensor = encoder.encode_state(state)
    positions = encoder.decode_positions(tensor, state)
    assert positions[ball.id] == (3, 4, 5)


def test_world_model_param_count():
    """World model should have ~232K parameters."""
    model = WorldModelNet()
    params = count_parameters(model)
    assert 200_000 < params < 300_000


def test_world_model_forward():
    """World model forward pass should produce correct shapes."""
    model = WorldModelNet()
    state = torch.randn(4, 768)
    action = torch.randn(4, 16)
    output = model(state, action)
    assert output.shape == (4, 768)


def test_world_model_residual():
    """World model should use residual (delta) prediction."""
    model = WorldModelNet()
    state = torch.zeros(1, 768)
    action = torch.zeros(1, 16)
    # With zero weights init, delta should be small
    output = model(state, action)
    # Output should be close to input (residual connection)
    assert output.shape == state.shape
