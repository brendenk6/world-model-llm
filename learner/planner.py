"""Use the learned world model for planning via simulation."""

import torch
from typing import List, Optional

from config import STATE_DIM, ACTION_DIM
from world.types import ActionType, Direction
from world.simulator import WorldState
from world.actions import Action
from learner.encoding import StateEncoder
from learner.world_model import WorldModelNet


class WorldModelPlanner:
    """Plans actions by simulating outcomes with the learned world model."""

    def __init__(self, world_model: WorldModelNet):
        self.model = world_model
        self.model.eval()
        self.encoder = StateEncoder()

    def evaluate_action(self, state: WorldState, agent_id: str,
                         action: Action, n_steps: int = 3) -> float:
        """Evaluate how 'good' an action is by predicting future states.

        Returns a score (lower = more change = more interesting).
        """
        state_tensor = self.encoder.encode_state(state)
        action_tensor = self.encoder.encode_action(action, state)

        with torch.no_grad():
            predicted = self.model(state_tensor.unsqueeze(0),
                                   action_tensor.unsqueeze(0))

        # Score = magnitude of state change (more change = more interesting)
        delta = (predicted.squeeze(0) - state_tensor).abs().sum().item()
        return delta

    def rank_actions(self, state: WorldState, agent_id: str,
                      candidate_actions: List[Action]) -> List[tuple]:
        """Rank candidate actions by predicted interestingness.

        Returns list of (score, action) sorted by score descending.
        """
        scored = []
        for action in candidate_actions:
            score = self.evaluate_action(state, agent_id, action)
            scored.append((score, action))
        scored.sort(key=lambda x: -x[0])
        return scored

    def suggest_action(self, state: WorldState, agent_id: str) -> Optional[Action]:
        """Suggest the most interesting action for an agent."""
        candidates = []

        # Generate candidate actions
        for direction in [Direction.NORTH, Direction.SOUTH,
                          Direction.EAST, Direction.WEST]:
            candidates.append(Action(agent_id, ActionType.MOVE, direction=direction))

        for oid in state.objects:
            candidates.append(Action(agent_id, ActionType.PICK_UP, target_id=oid))
            for direction in [Direction.NORTH, Direction.SOUTH,
                              Direction.EAST, Direction.WEST]:
                candidates.append(Action(agent_id, ActionType.PUSH,
                                          target_id=oid, direction=direction))

        if state.agents[agent_id].holding:
            for direction in [Direction.NORTH, Direction.SOUTH,
                              Direction.EAST, Direction.WEST]:
                candidates.append(Action(agent_id, ActionType.PUT_DOWN,
                                          direction=direction))

        ranked = self.rank_actions(state, agent_id, candidates)
        if ranked:
            return ranked[0][1]
        return None
