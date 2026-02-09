"""Tests for language generation."""

import pytest
from world.types import Direction, ActionType
from world.entities import make_ball, make_table, make_box, Agent
from world.simulator import WorldState, Simulator
from world.actions import Action
from language.describe import Describer
from language.narrate import Narrator
from language.explain import Explainer


def test_describe_state():
    """Description should mention all objects."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    table = make_table("brown", (3, 3, 0))
    state.add_object(ball)
    state.add_object(table)
    agent = Agent(id="alice", position=(0, 0, 0), name="Alice")
    state.add_agent(agent)

    describer = Describer()
    text = describer.describe_state(state)
    assert "red ball" in text.lower()
    assert "brown table" in text.lower()
    assert "alice" in text.lower()


def test_narrate_move():
    """Moving should narrate with direction."""
    state = WorldState()
    agent = Agent(id="alice", position=(5, 5, 0), name="Alice",
                  facing=Direction.NORTH, reach=3)
    state.add_agent(agent)

    sim = Simulator(state)
    sim.step({"alice": Action("alice", ActionType.MOVE, direction=Direction.EAST)})

    narrator = Narrator()
    text = narrator.narrate_transition(sim.history[-1])
    assert "alice" in text.lower()
    assert "east" in text.lower()


def test_narrate_pickup():
    """Picking up should narrate the object."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)
    agent = Agent(id="alice", position=(5, 5, 0), name="Alice", reach=3)
    state.add_agent(agent)

    sim = Simulator(state)
    sim.step({"alice": Action("alice", ActionType.PICK_UP, target_id=ball.id)})

    narrator = Narrator()
    text = narrator.narrate_transition(sim.history[-1])
    assert "alice" in text.lower()
    assert "red ball" in text.lower()


def test_causal_explanation():
    """Explainer should identify causes of events."""
    explainer = Explainer()
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)

    text = explainer.explain_state(ball.id, state)
    assert "floor" in text.lower()
