"""WorldState, StateDiff, Simulator with step() and fork()."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
import copy

from config import GRID_SIZE, MAX_EPISODE_LENGTH
from world.types import Position, ActionType
from world.entities import WorldObject, Agent
from world.physics import PhysicsEngine
from world.actions import Action, ActionExecutor


@dataclass
class StateDiff:
    """Captures what changed between two states.
    This is the bridge between simulation and language."""
    moved: List[Tuple[str, Position, Position]]              # (id, old_pos, new_pos)
    picked_up: List[Tuple[str, str]]                         # (obj_id, agent_id)
    put_down: List[Tuple[str, Position]]                     # (obj_id, new_pos)
    fell: List[Tuple[str, Position, Position]]                # (id, from, to) gravity
    containment_changes: List[Tuple[str, Optional[str], Optional[str]]]  # (obj, old_cont, new_cont)
    support_changes: List[Tuple[str, Optional[str], Optional[str]]]      # (obj, old_sup, new_sup)
    pushed: List[Tuple[str, str, Position, Position]]        # (obj_id, agent_id, from, to)

    @staticmethod
    def empty() -> 'StateDiff':
        return StateDiff([], [], [], [], [], [], [])


@dataclass
class WorldState:
    objects: Dict[str, WorldObject] = field(default_factory=dict)
    agents: Dict[str, Agent] = field(default_factory=dict)
    tick: int = 0

    def copy(self) -> 'WorldState':
        new_objects = {k: v.copy() for k, v in self.objects.items()}
        new_agents = {k: v.copy() for k, v in self.agents.items()}
        return WorldState(objects=new_objects, agents=new_agents, tick=self.tick)

    def add_object(self, obj: WorldObject):
        self.objects[obj.id] = obj

    def add_agent(self, agent: Agent):
        self.agents[agent.id] = agent

    def diff(self, other: 'WorldState') -> StateDiff:
        """Compute what changed from self to other."""
        moved = []
        picked_up = []
        put_down = []
        containment_changes = []
        support_changes = []

        for obj_id in self.objects:
            if obj_id not in other.objects:
                continue
            old = self.objects[obj_id]
            new = other.objects[obj_id]

            if old.position != new.position and old.held_by is None and new.held_by is None:
                moved.append((obj_id, old.position, new.position))
            if old.held_by is None and new.held_by is not None:
                picked_up.append((obj_id, new.held_by))
            if old.held_by is not None and new.held_by is None:
                put_down.append((obj_id, new.position))
            if old.contained_in != new.contained_in:
                containment_changes.append((obj_id, old.contained_in, new.contained_in))
            if old.resting_on != new.resting_on:
                support_changes.append((obj_id, old.resting_on, new.resting_on))

        # Agent position changes
        for agent_id in self.agents:
            if agent_id not in other.agents:
                continue
            old = self.agents[agent_id]
            new = other.agents[agent_id]
            if old.position != new.position:
                moved.append((agent_id, old.position, new.position))

        return StateDiff(
            moved=moved, picked_up=picked_up, put_down=put_down,
            fell=[], containment_changes=containment_changes,
            support_changes=support_changes, pushed=[],
        )


@dataclass
class Transition:
    state_before: WorldState
    actions: Dict[str, Action]
    state_after: WorldState
    diff: StateDiff


class Simulator:
    def __init__(self, initial_state: WorldState):
        self.state = initial_state
        self.physics = PhysicsEngine(GRID_SIZE)
        self.executor = ActionExecutor(self.physics)
        self.history: List[Transition] = []

    def step(self, actions: Dict[str, Action]) -> Tuple[WorldState, StateDiff]:
        """Execute one time step. Returns (new_state, diff)."""
        old_state = self.state
        new_state = old_state.copy()

        # Record pre-action positions for diff tracking
        pre_positions = {oid: obj.position for oid, obj in new_state.objects.items()}
        pre_held = {oid: obj.held_by for oid, obj in new_state.objects.items()}
        pre_contained = {oid: obj.contained_in for oid, obj in new_state.objects.items()}
        pre_support = {oid: obj.resting_on for oid, obj in new_state.objects.items()}

        diff = StateDiff.empty()

        # Execute all agent actions (deterministic ordering by agent id)
        for agent_id in sorted(actions.keys()):
            action = actions[agent_id]
            result_state = self.executor.execute(new_state, action)
            # Track specific action effects
            if action.action_type == ActionType.PICK_UP and action.target_id:
                obj = result_state.objects.get(action.target_id)
                if obj and obj.held_by == agent_id:
                    diff.picked_up.append((action.target_id, agent_id))
            elif action.action_type == ActionType.PUT_DOWN:
                agent = result_state.agents[agent_id]
                if agent.holding is None:  # successfully put down
                    obj_id = new_state.agents[agent_id].holding
                    if obj_id:
                        obj = result_state.objects[obj_id]
                        diff.put_down.append((obj_id, obj.position))
            elif action.action_type == ActionType.PUSH and action.target_id:
                obj_old = new_state.objects.get(action.target_id)
                obj_new = result_state.objects.get(action.target_id)
                if obj_old and obj_new and obj_old.position != obj_new.position:
                    diff.pushed.append((action.target_id, agent_id,
                                        obj_old.position, obj_new.position))
            new_state = result_state

        # Apply physics (gravity, support updates)
        falls, support_changes = self.physics.resolve_physics(new_state)
        diff.fell.extend(falls)
        diff.support_changes.extend(support_changes)

        # Compute remaining diffs (moves)
        for obj_id, obj in new_state.objects.items():
            old_pos = pre_positions.get(obj_id)
            if old_pos and old_pos != obj.position:
                # Check it's not already tracked as fell, picked_up, put_down, pushed
                already_tracked = (
                    any(f[0] == obj_id for f in diff.fell)
                    or any(p[0] == obj_id for p in diff.picked_up)
                    or any(p[0] == obj_id for p in diff.put_down)
                    or any(p[0] == obj_id for p in diff.pushed)
                )
                if not already_tracked:
                    diff.moved.append((obj_id, old_pos, obj.position))

        # Track agent moves
        for agent_id in new_state.agents:
            if agent_id in old_state.agents:
                old_pos = old_state.agents[agent_id].position
                new_pos = new_state.agents[agent_id].position
                if old_pos != new_pos:
                    diff.moved.append((agent_id, old_pos, new_pos))

        # Containment changes
        for obj_id, obj in new_state.objects.items():
            old_cont = pre_contained.get(obj_id)
            if old_cont != obj.contained_in:
                diff.containment_changes.append((obj_id, old_cont, obj.contained_in))

        new_state.tick = old_state.tick + 1
        self.state = new_state
        self.history.append(Transition(old_state, actions, new_state, diff))
        return new_state, diff

    def fork(self) -> 'Simulator':
        """Create an independent copy for counterfactual reasoning."""
        return Simulator(self.state.copy())

    def run_episode(self, policy_fn: Callable, max_steps: int = MAX_EPISODE_LENGTH
                    ) -> List[Transition]:
        """Run a full episode with given policy. Returns trajectory."""
        trajectory = []
        for _ in range(max_steps):
            actions = {}
            for agent_id in self.state.agents:
                actions[agent_id] = policy_fn(self.state, agent_id)
            new_state, diff = self.step(actions)
            trajectory.append(self.history[-1])
        return trajectory
