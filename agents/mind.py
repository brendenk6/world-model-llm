"""Belief state and theory of mind for agents."""

from typing import Dict, List, Optional

from world.types import Position
from world.simulator import WorldState
from agents.perception import Observation, FieldOfView
from agents.memory import EpisodicMemory, WorkingMemory


class BeliefState:
    """Maintains an agent's beliefs by integrating observations over time."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.episodic = EpisodicMemory()
        self.working = WorkingMemory()

    def update(self, observation: Observation):
        """Integrate new observation into beliefs."""
        self.episodic.add(observation)
        for oid, obj in observation.visible_objects.items():
            self.working.believed_positions[oid] = obj.position
            self.working.believed_holders[oid] = obj.held_by
            self.working.known_objects.add(oid)
            self.working.last_updated[oid] = observation.tick

    def believes_position(self, object_id: str) -> Optional[Position]:
        return self.working.believed_positions.get(object_id)

    def believes_holder(self, object_id: str) -> Optional[str]:
        return self.working.believed_holders.get(object_id)

    def staleness(self, object_id: str, current_tick: int) -> int:
        """How many ticks since this agent last observed this object?"""
        last = self.working.last_updated.get(object_id)
        if last is None:
            return current_tick  # never seen
        return current_tick - last


class TheoryOfMind:
    """What does agent A think agent B believes?

    Maintains first-person beliefs and models of other agents' beliefs.
    """

    def __init__(self, self_id: str, other_ids: List[str]):
        self.self_id = self_id
        self.self_belief = BeliefState(self_id)
        self.other_beliefs: Dict[str, BeliefState] = {
            oid: BeliefState(oid) for oid in other_ids
        }
        self.fov = FieldOfView()

    def update_all(self, state: WorldState, self_observation: Observation):
        """Update own beliefs AND model of others' beliefs."""
        self.self_belief.update(self_observation)

        # For each visible other agent, estimate what they can see
        for other_id, other_agent in self_observation.visible_agents.items():
            if other_id not in self.other_beliefs:
                self.other_beliefs[other_id] = BeliefState(other_id)
            # Estimate what the other agent can observe
            estimated_obs = self._estimate_other_observation(
                state, other_id, self_observation
            )
            self.other_beliefs[other_id].update(estimated_obs)

    def _estimate_other_observation(self, state: WorldState, other_id: str,
                                     self_observation: Observation) -> Observation:
        """Estimate what another agent can see, based on our observation of them."""
        other_agent = state.agents.get(other_id)
        if other_agent is None:
            # Agent not in state, return empty observation
            return Observation(
                visible_objects={}, visible_agents={},
                agent_position=(0, 0, 0), agent_facing=other_agent.facing if other_agent else None,
                tick=self_observation.tick,
            )

        # Use the FOV calculator for the other agent
        return self.fov.observe(state, other_id)

    def what_does_other_believe(self, other_id: str, object_id: str) -> Optional[Position]:
        """Where does this agent think the other agent believes the object is?"""
        if other_id not in self.other_beliefs:
            return None
        return self.other_beliefs[other_id].believes_position(object_id)

    def has_false_belief(self, other_id: str, object_id: str,
                          actual_state: WorldState) -> bool:
        """Does the other agent have a false belief about this object's position?"""
        believed = self.what_does_other_believe(other_id, object_id)
        if believed is None:
            return False
        actual_obj = actual_state.objects.get(object_id)
        if actual_obj is None:
            return True  # object doesn't exist but agent thinks it does
        return believed != actual_obj.position
