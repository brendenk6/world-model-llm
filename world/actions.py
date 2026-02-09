"""Action definitions, validation, and execution."""

from dataclasses import dataclass
from typing import Optional, Tuple, TYPE_CHECKING

from world.types import ActionType, Direction, Position
from world.physics import PhysicsEngine, _manhattan_distance, _in_bounds

if TYPE_CHECKING:
    from world.simulator import WorldState


@dataclass
class Action:
    agent_id: str
    action_type: ActionType
    target_id: Optional[str] = None    # object to interact with
    direction: Optional[Direction] = None  # for MOVE, PUSH


class ActionExecutor:
    def __init__(self, physics: PhysicsEngine):
        self.physics = physics

    def validate(self, state: 'WorldState', action: Action) -> Tuple[bool, str]:
        """Check if action is valid. Returns (valid, reason)."""
        agent = state.agents.get(action.agent_id)
        if agent is None:
            return False, f"Agent {action.agent_id} not found"

        if action.action_type == ActionType.MOVE:
            return self._validate_move(state, agent, action)
        elif action.action_type == ActionType.PICK_UP:
            return self._validate_pick_up(state, agent, action)
        elif action.action_type == ActionType.PUT_DOWN:
            return self._validate_put_down(state, agent, action)
        elif action.action_type == ActionType.PUSH:
            return self._validate_push(state, agent, action)
        elif action.action_type == ActionType.LOOK:
            return True, "ok"
        elif action.action_type == ActionType.WAIT:
            return True, "ok"
        return False, f"Unknown action type: {action.action_type}"

    def _validate_move(self, state, agent, action) -> Tuple[bool, str]:
        if action.direction is None:
            return False, "MOVE requires a direction"
        dx, dy, dz = action.direction.value
        new_pos = (agent.position[0] + dx, agent.position[1] + dy,
                   agent.position[2] + dz)
        if not _in_bounds(new_pos):
            return False, "Target cell out of bounds"
        if self.physics.check_collision(state, agent.id, new_pos):
            return False, "Target cell is occupied"
        return True, "ok"

    def _validate_pick_up(self, state, agent, action) -> Tuple[bool, str]:
        if action.target_id is None:
            return False, "PICK_UP requires a target"
        if agent.holding is not None:
            return False, "Agent is already holding something"
        obj = state.objects.get(action.target_id)
        if obj is None:
            return False, f"Object {action.target_id} not found"
        if not obj.properties or not obj.properties.is_movable:
            return False, "Object is not movable"
        if obj.held_by is not None:
            return False, "Object is already held"
        if _manhattan_distance(agent.position, obj.position) > agent.reach:
            return False, "Object out of reach"
        return True, "ok"

    def _validate_put_down(self, state, agent, action) -> Tuple[bool, str]:
        if agent.holding is None:
            return False, "Agent is not holding anything"
        if action.direction is None and action.target_id is None:
            return False, "PUT_DOWN requires a direction or target container"
        if action.target_id:
            target = state.objects.get(action.target_id)
            if target and _manhattan_distance(agent.position, target.position) > agent.reach:
                return False, "Target container out of reach"
        return True, "ok"

    def _validate_push(self, state, agent, action) -> Tuple[bool, str]:
        if action.target_id is None:
            return False, "PUSH requires a target"
        if action.direction is None:
            return False, "PUSH requires a direction"
        obj = state.objects.get(action.target_id)
        if obj is None:
            return False, f"Object {action.target_id} not found"
        if not obj.properties or not obj.properties.is_movable:
            return False, "Object is not movable"
        if _manhattan_distance(agent.position, obj.position) > agent.reach:
            return False, "Object out of reach"
        # Check destination
        dx, dy, dz = action.direction.value
        size = obj.properties.size if obj.properties else (1, 1, 1)
        new_pos = (obj.position[0] + dx, obj.position[1] + dy, obj.position[2] + dz)
        if self.physics.check_collision(state, obj.id, new_pos, size):
            return False, "Destination is blocked"
        return True, "ok"

    def execute(self, state: 'WorldState', action: Action) -> 'WorldState':
        """Execute action on a copy of state. Returns new state with physics resolved."""
        new_state = state.copy()
        valid, reason = self.validate(new_state, action)
        if not valid:
            return new_state  # invalid actions are no-ops

        agent = new_state.agents[action.agent_id]

        if action.action_type == ActionType.MOVE:
            dx, dy, dz = action.direction.value
            agent.position = (agent.position[0] + dx, agent.position[1] + dy,
                              agent.position[2] + dz)
            # Update facing direction for horizontal moves
            if dz == 0:
                agent.facing = action.direction

        elif action.action_type == ActionType.PICK_UP:
            obj = new_state.objects[action.target_id]
            obj.held_by = agent.id
            agent.holding = obj.id
            # Remove from surface/container
            if obj.resting_on is not None:
                obj.resting_on = None
            if obj.contained_in is not None:
                container = new_state.objects[obj.contained_in]
                container.contents.remove(obj.id)
                obj.contained_in = None

        elif action.action_type == ActionType.PUT_DOWN:
            obj = new_state.objects[agent.holding]
            obj.held_by = None
            agent.holding = None

            if action.target_id and action.target_id in new_state.objects:
                # Put into container
                container = new_state.objects[action.target_id]
                if (container.properties and container.properties.is_container
                        and self.physics.check_containment(new_state, obj.id, action.target_id)):
                    obj.contained_in = container.id
                    container.contents.append(obj.id)
                    obj.position = container.position
                else:
                    # Can't contain, place adjacent to agent
                    self._place_near_agent(new_state, agent, obj)
            elif action.direction is not None:
                dx, dy, dz = action.direction.value
                target_pos = (agent.position[0] + dx, agent.position[1] + dy,
                              agent.position[2] + dz)
                size = obj.properties.size if obj.properties else (1, 1, 1)
                if (_in_bounds(target_pos)
                        and not self.physics.check_collision(new_state, obj.id, target_pos, size)):
                    obj.position = target_pos
                else:
                    self._place_near_agent(new_state, agent, obj)
            else:
                self._place_near_agent(new_state, agent, obj)

        elif action.action_type == ActionType.PUSH:
            obj = new_state.objects[action.target_id]
            dx, dy, dz = action.direction.value
            obj.position = (obj.position[0] + dx, obj.position[1] + dy,
                            obj.position[2] + dz)
            obj.resting_on = None
            # Move any objects resting on the pushed object
            for other_id, other in new_state.objects.items():
                if other.resting_on == obj.id:
                    other.position = (other.position[0] + dx, other.position[1] + dy,
                                      other.position[2] + dz)

        elif action.action_type == ActionType.LOOK:
            # Update facing if direction specified
            if action.direction is not None:
                agent.facing = action.direction

        # WAIT is a no-op

        return new_state

    def _place_near_agent(self, state, agent, obj):
        """Place object at agent's feet (same x,y, z=0 or on nearest surface)."""
        obj.position = (agent.position[0], agent.position[1], 0)
