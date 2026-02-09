"""Tests for the physics engine."""

import pytest
from world.types import Direction
from world.entities import make_ball, make_table, make_box, Agent
from world.simulator import WorldState, Simulator
from world.physics import PhysicsEngine
from world.actions import Action
from world.types import ActionType


def test_gravity_ball_falls_to_floor():
    """Ball at height should fall to floor."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 5))
    state.add_object(ball)

    pe = PhysicsEngine()
    falls, _ = pe.resolve_physics(state)
    assert state.objects[ball.id].position[2] == 0
    assert len(falls) > 0


def test_gravity_ball_on_table_stays():
    """Ball on a table should not fall."""
    state = WorldState()
    table = make_table("brown", (3, 3, 0))
    ball = make_ball("red", (4, 4, 1))
    ball.resting_on = table.id
    state.add_object(table)
    state.add_object(ball)

    pe = PhysicsEngine()
    falls, _ = pe.resolve_physics(state)
    assert state.objects[ball.id].position == (4, 4, 1)


def test_collision_prevents_overlap():
    """Two objects cannot occupy the same cell."""
    state = WorldState()
    ball1 = make_ball("red", (5, 5, 0))
    ball2 = make_ball("blue", (4, 5, 0))
    state.add_object(ball1)
    state.add_object(ball2)

    pe = PhysicsEngine()
    blocked = pe.check_collision(state, ball1.id, (4, 5, 0))
    assert blocked is True


def test_containment():
    """Small object should fit in a box."""
    state = WorldState()
    box = make_box("brown", (5, 5, 0))
    ball = make_ball("red", (5, 5, 0))
    state.add_object(box)
    state.add_object(ball)

    pe = PhysicsEngine()
    assert pe.check_containment(state, ball.id, box.id) is True


def test_fork_independence():
    """Forked simulator should be independent."""
    state = WorldState()
    agent = Agent(id="alice", position=(0, 0, 0), name="Alice")
    state.add_agent(agent)

    sim1 = Simulator(state.copy())
    sim2 = sim1.fork()

    sim1.step({"alice": Action("alice", ActionType.MOVE, direction=Direction.EAST)})
    assert sim1.state.agents["alice"].position == (1, 0, 0)
    assert sim2.state.agents["alice"].position == (0, 0, 0)


def test_100_step_episode():
    """Simulator should run 100 steps without errors."""
    state = WorldState()
    ball = make_ball("red", (5, 5, 0))
    state.add_object(ball)
    agent = Agent(id="alice", position=(0, 0, 0))
    state.add_agent(agent)

    sim = Simulator(state)
    for _ in range(100):
        sim.step({"alice": Action("alice", ActionType.WAIT)})

    assert sim.state.tick == 100
