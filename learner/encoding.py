"""State/action tensor encoding for neural networks.

Encoding scheme:
- Per-object: 32 floats (type_onehot(5) + position(3) + weight(1) + size(3) +
  color_onehot(8) + material_onehot(4) + is_container(1) + is_surface(1) +
  is_movable(1) + held_by_onehot(3) + contained_in_idx(1) + resting_on_idx(1))
- Per-agent: 10 floats (position(3) + facing_onehot(6) + holding_idx(1))
- Full state: MAX_OBJECTS*32 + MAX_AGENTS*10 = 660, padded to 768
- Action: 16 floats (type_onehot(6) + agent_idx(1) + target_idx(1) +
  direction_onehot(6) + padding(2))
"""

import torch
import numpy as np
from typing import Dict, List, Optional

from config import (MAX_OBJECTS, MAX_AGENTS, STATE_DIM, ACTION_DIM,
                    OBJECT_ENCODING_DIM, AGENT_ENCODING_DIM, COLORS, GRID_SIZE)
from world.types import ObjectType, Material, Direction, ActionType, Position
from world.entities import WorldObject, Agent
from world.simulator import WorldState
from world.actions import Action
from agents.perception import Observation


# Enum ordering for consistent encoding
OBJECT_TYPES = list(ObjectType)
MATERIALS = list(Material)
DIRECTIONS = list(Direction)
ACTION_TYPES = list(ActionType)


class StateEncoder:
    """Encodes/decodes WorldState <-> torch.Tensor."""

    def encode_object(self, obj: WorldObject, obj_index_map: Dict[str, int],
                      agent_index_map: Dict[str, int]) -> np.ndarray:
        """Encode a single object as a 32-float vector."""
        vec = np.zeros(OBJECT_ENCODING_DIM, dtype=np.float32)
        idx = 0

        # Object type one-hot (5)
        if obj.object_type in OBJECT_TYPES:
            vec[idx + OBJECT_TYPES.index(obj.object_type)] = 1.0
        idx += len(OBJECT_TYPES)

        # Position normalized to [0,1] (3)
        vec[idx] = obj.position[0] / max(1, GRID_SIZE[0] - 1)
        vec[idx + 1] = obj.position[1] / max(1, GRID_SIZE[1] - 1)
        vec[idx + 2] = obj.position[2] / max(1, GRID_SIZE[2] - 1)
        idx += 3

        if obj.properties:
            # Weight normalized (1)
            vec[idx] = min(obj.properties.weight / 50.0, 1.0)
            idx += 1

            # Size (3)
            vec[idx] = obj.properties.size[0] / GRID_SIZE[0]
            vec[idx + 1] = obj.properties.size[1] / GRID_SIZE[1]
            vec[idx + 2] = obj.properties.size[2] / GRID_SIZE[2]
            idx += 3

            # Color one-hot (8)
            if obj.properties.color in COLORS:
                vec[idx + COLORS.index(obj.properties.color)] = 1.0
            idx += len(COLORS)

            # Material one-hot (4)
            if obj.properties.material in MATERIALS:
                vec[idx + MATERIALS.index(obj.properties.material)] = 1.0
            idx += len(MATERIALS)

            # Boolean properties (3)
            vec[idx] = 1.0 if obj.properties.is_container else 0.0
            vec[idx + 1] = 1.0 if obj.properties.is_surface else 0.0
            vec[idx + 2] = 1.0 if obj.properties.is_movable else 0.0
            idx += 3
        else:
            idx += 1 + 3 + len(COLORS) + len(MATERIALS) + 3

        # Held by agent (one-hot, MAX_AGENTS + 1 for "not held", but we use 3 slots)
        if obj.held_by and obj.held_by in agent_index_map:
            agent_slot = agent_index_map[obj.held_by]
            if agent_slot < 3:
                vec[idx + agent_slot] = 1.0
        idx += 3

        # Contained in object index (-1 normalized for "none")
        if obj.contained_in and obj.contained_in in obj_index_map:
            vec[idx] = (obj_index_map[obj.contained_in] + 1) / MAX_OBJECTS
        else:
            vec[idx] = 0.0
        idx += 1

        # Resting on object index
        if obj.resting_on and obj.resting_on in obj_index_map:
            vec[idx] = (obj_index_map[obj.resting_on] + 1) / MAX_OBJECTS
        else:
            vec[idx] = 0.0

        return vec

    def encode_agent(self, agent: Agent, obj_index_map: Dict[str, int]) -> np.ndarray:
        """Encode a single agent as a 10-float vector."""
        vec = np.zeros(AGENT_ENCODING_DIM, dtype=np.float32)
        idx = 0

        # Position normalized (3)
        vec[idx] = agent.position[0] / max(1, GRID_SIZE[0] - 1)
        vec[idx + 1] = agent.position[1] / max(1, GRID_SIZE[1] - 1)
        vec[idx + 2] = agent.position[2] / max(1, GRID_SIZE[2] - 1)
        idx += 3

        # Facing direction one-hot (6)
        if agent.facing in DIRECTIONS:
            vec[idx + DIRECTIONS.index(agent.facing)] = 1.0
        idx += len(DIRECTIONS)

        # Holding object index
        if agent.holding and agent.holding in obj_index_map:
            vec[idx] = (obj_index_map[agent.holding] + 1) / MAX_OBJECTS
        else:
            vec[idx] = 0.0

        return vec

    def encode_state(self, state: WorldState) -> torch.Tensor:
        """Encode full WorldState as a (STATE_DIM,) tensor."""
        # Sort objects and agents by ID for consistent ordering
        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        sorted_agent_ids = sorted(state.agents.keys())[:MAX_AGENTS]

        obj_index_map = {oid: i for i, oid in enumerate(sorted_obj_ids)}
        agent_index_map = {aid: i for i, aid in enumerate(sorted_agent_ids)}

        vec = np.zeros(STATE_DIM, dtype=np.float32)
        offset = 0

        # Encode objects
        for i, oid in enumerate(sorted_obj_ids):
            obj_vec = self.encode_object(state.objects[oid], obj_index_map, agent_index_map)
            vec[offset:offset + OBJECT_ENCODING_DIM] = obj_vec
            offset += OBJECT_ENCODING_DIM

        # Skip remaining object slots
        offset = MAX_OBJECTS * OBJECT_ENCODING_DIM

        # Encode agents
        for i, aid in enumerate(sorted_agent_ids):
            agent_vec = self.encode_agent(state.agents[aid], obj_index_map)
            vec[offset:offset + AGENT_ENCODING_DIM] = agent_vec
            offset += AGENT_ENCODING_DIM

        return torch.from_numpy(vec)

    def encode_action(self, action: Action, state: WorldState) -> torch.Tensor:
        """Encode an action as a (ACTION_DIM,) tensor."""
        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        sorted_agent_ids = sorted(state.agents.keys())[:MAX_AGENTS]
        obj_index_map = {oid: i for i, oid in enumerate(sorted_obj_ids)}
        agent_index_map = {aid: i for i, aid in enumerate(sorted_agent_ids)}

        vec = np.zeros(ACTION_DIM, dtype=np.float32)
        idx = 0

        # Action type one-hot (6)
        if action.action_type in ACTION_TYPES:
            vec[idx + ACTION_TYPES.index(action.action_type)] = 1.0
        idx += len(ACTION_TYPES)

        # Agent index (1)
        if action.agent_id in agent_index_map:
            vec[idx] = agent_index_map[action.agent_id] / max(1, MAX_AGENTS - 1)
        idx += 1

        # Target object index (1)
        if action.target_id and action.target_id in obj_index_map:
            vec[idx] = (obj_index_map[action.target_id] + 1) / MAX_OBJECTS
        idx += 1

        # Direction one-hot (6)
        if action.direction and action.direction in DIRECTIONS:
            vec[idx + DIRECTIONS.index(action.direction)] = 1.0
        idx += 6

        return torch.from_numpy(vec)

    def encode_actions(self, actions: Dict[str, Action],
                       state: WorldState) -> torch.Tensor:
        """Encode all actions for a step as a single (ACTION_DIM,) tensor.
        Uses the first agent's action (for single-agent scenarios) or
        concatenates for multi-agent."""
        # For simplicity, encode only the first agent's action
        # In practice, we'd want to handle multi-agent encoding differently
        if not actions:
            return torch.zeros(ACTION_DIM)
        first_action = next(iter(actions.values()))
        return self.encode_action(first_action, state)

    def encode_observation(self, obs: Observation) -> torch.Tensor:
        """Encode an observation as a (STATE_DIM,) tensor.
        Unobserved objects are zero-padded."""
        # Build a partial state from the observation
        partial = WorldState()
        for oid, obj in obs.visible_objects.items():
            partial.add_object(obj)
        # Add a dummy agent for the observer
        observer = Agent(id="observer", position=obs.agent_position,
                         facing=obs.agent_facing)
        partial.add_agent(observer)
        for aid, ag in obs.visible_agents.items():
            partial.add_agent(ag)
        return self.encode_state(partial)

    def decode_positions(self, tensor: torch.Tensor,
                         template: WorldState) -> Dict[str, Position]:
        """Decode predicted positions from a state tensor, using template
        for object ordering."""
        sorted_obj_ids = sorted(template.objects.keys())[:MAX_OBJECTS]
        positions = {}

        for i, oid in enumerate(sorted_obj_ids):
            offset = i * OBJECT_ENCODING_DIM
            # Position is at offset + 5 (after type one-hot)
            x = tensor[offset + 5].item() * (GRID_SIZE[0] - 1)
            y = tensor[offset + 6].item() * (GRID_SIZE[1] - 1)
            z = tensor[offset + 7].item() * (GRID_SIZE[2] - 1)
            positions[oid] = (round(x), round(y), round(z))

        return positions
