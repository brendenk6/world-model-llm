"""Tests for agent perception, memory, and theory of mind."""

import pytest
from world.types import Direction
from world.entities import make_ball, Agent
from world.simulator import WorldState
from agents.perception import FieldOfView
from agents.mind import BeliefState, TheoryOfMind


def test_agent_sees_nearby_object():
    """Agent should see objects in their field of view."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)
    agent = Agent(id="alice", position=(4, 5, 0), facing=Direction.EAST)
    state.add_agent(agent)

    fov = FieldOfView()
    obs = fov.observe(state, "alice")
    assert ball.id in obs.visible_objects


def test_agent_cannot_see_behind():
    """Agent should not see objects behind them."""
    state = WorldState()
    ball = make_ball("red", (1, 5, 0))
    state.add_object(ball)
    agent = Agent(id="alice", position=(5, 5, 0), facing=Direction.EAST)
    state.add_agent(agent)

    fov = FieldOfView()
    obs = fov.observe(state, "alice")
    assert ball.id not in obs.visible_objects


def test_belief_tracks_position():
    """Belief state should track object positions from observations."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)
    agent = Agent(id="alice", position=(4, 5, 0), facing=Direction.EAST)
    state.add_agent(agent)

    fov = FieldOfView()
    belief = BeliefState("alice")
    obs = fov.observe(state, "alice")
    belief.update(obs)

    assert belief.believes_position(ball.id) == (5, 5, 0)


def test_sally_anne():
    """Sally-Anne false belief test.

    Both agents see ball. One turns away. Ball is moved.
    The turned-away agent should still believe ball is at original position.
    """
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)

    alice = Agent(id="alice", position=(4, 5, 0), facing=Direction.EAST)
    bob = Agent(id="bob", position=(6, 5, 0), facing=Direction.WEST)
    state.add_agent(alice)
    state.add_agent(bob)

    fov = FieldOfView()
    tom = TheoryOfMind("alice", ["bob"])

    # Both see ball initially
    obs_a = fov.observe(state, "alice")
    tom.update_all(state, obs_a)
    obs_b = fov.observe(state, "bob")
    tom.other_beliefs["bob"].update(obs_b)

    assert tom.self_belief.believes_position(ball.id) == (5, 5, 0)
    assert tom.what_does_other_believe("bob", ball.id) == (5, 5, 0)

    # Bob turns away
    state.agents["bob"].facing = Direction.EAST

    # Ball moves
    ball.position = (5, 6, 0)
    state.tick = 1

    # Alice sees new state, Bob doesn't update
    obs_a2 = fov.observe(state, "alice")
    tom.update_all(state, obs_a2)

    # Alice knows ball moved
    assert tom.self_belief.believes_position(ball.id) == (5, 6, 0)
    # Alice thinks Bob still believes ball is at old position
    assert tom.what_does_other_believe("bob", ball.id) == (5, 5, 0)
    # Bob has a false belief
    assert tom.has_false_belief("bob", ball.id, state) is True
