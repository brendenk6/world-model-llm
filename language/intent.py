"""Goals + actions -> text: narrate agent intentions and beliefs."""

from typing import Optional

from world.simulator import WorldState
from world.entities import Agent
from agents.mind import TheoryOfMind, BeliefState
from language.vocabulary import object_name, agent_name
from language.templates import (BELIEF_TEMPLATES, select_template)


class IntentNarrator:
    """Narrates what agents believe and intend."""

    def narrate_belief(self, agent_id: str, object_id: str,
                        state: WorldState, beliefs: BeliefState) -> str:
        """Describe what an agent believes about an object's location."""
        agent = state.agents.get(agent_id)
        obj = state.objects.get(object_id)
        if not agent or not obj:
            return ""

        name = agent_name(agent)
        obj_name = object_name(obj)
        believed_pos = beliefs.believes_position(object_id)
        actual_pos = obj.position

        if believed_pos is None:
            return select_template(BELIEF_TEMPLATES, {
                "agent": name,
                "name": obj_name,
            }) or f"{name} doesn't know where {obj_name} is."

        if believed_pos != actual_pos:
            # False belief
            location = self._position_description(believed_pos, state)
            staleness = beliefs.staleness(object_id, state.tick)
            result = f"{name} thinks {obj_name} is {location}."
            if staleness > 0:
                result += f" {name} hasn't seen it for {staleness} steps."
            return result

        # Correct belief
        location = self._position_description(actual_pos, state)
        return f"{name} knows {obj_name} is {location}."

    def narrate_theory_of_mind(self, tom: TheoryOfMind, object_id: str,
                                other_id: str, state: WorldState) -> str:
        """Describe what self_agent thinks other_agent believes."""
        self_agent = state.agents.get(tom.self_id)
        other_agent = state.agents.get(other_id)
        obj = state.objects.get(object_id)
        if not self_agent or not other_agent or not obj:
            return ""

        self_name = agent_name(self_agent)
        other_name = agent_name(other_agent)
        obj_name = object_name(obj)

        other_believed = tom.what_does_other_believe(other_id, object_id)
        actual_pos = obj.position

        if other_believed is None:
            return (f"{self_name} thinks {other_name} doesn't know "
                    f"where {obj_name} is.")

        if other_believed != actual_pos:
            believed_loc = self._position_description(other_believed, state)
            actual_loc = self._position_description(actual_pos, state)
            return (f"{self_name} thinks {other_name} believes {obj_name} "
                    f"is {believed_loc}, but it's actually {actual_loc}. "
                    f"{other_name} was not looking when it was moved.")

        believed_loc = self._position_description(other_believed, state)
        return (f"{self_name} thinks {other_name} correctly believes "
                f"{obj_name} is {believed_loc}.")

    def _position_description(self, pos: tuple, state: WorldState) -> str:
        """Convert a position to a natural description."""
        # Check if position matches a known object's surface
        for obj in state.objects.values():
            if not obj.properties:
                continue
            if obj.properties.is_surface:
                size = obj.properties.size
                top_z = obj.position[2] + size[2]
                if (pos[2] == top_z
                        and obj.position[0] <= pos[0] < obj.position[0] + size[0]
                        and obj.position[1] <= pos[1] < obj.position[1] + size[1]):
                    return f"on {object_name(obj)}"
            if obj.properties.is_container and pos == obj.position:
                return f"in {object_name(obj)}"

        if pos[2] == 0:
            return "on the floor"

        return f"at position ({pos[0]}, {pos[1]}, {pos[2]})"
