"""State -> text: describe the current world state in natural language."""

from typing import Optional

from world.simulator import WorldState
from world.entities import WorldObject, Agent
from agents.mind import BeliefState
from language.vocabulary import (object_name, agent_name, manhattan_distance,
                                  DIRECTION_WORDS)
from language.templates import (DESCRIPTION_TEMPLATES, fill_template,
                                 select_template)


class Describer:
    """Converts WorldState to natural language descriptions."""

    def describe_state(self, state: WorldState) -> str:
        """Describe the full world state."""
        sentences = []

        # Describe objects
        for obj in state.objects.values():
            desc = self._describe_object(obj, state)
            if desc:
                sentences.append(desc)

        # Describe agents
        for agent in state.agents.values():
            desc = self._describe_agent(agent, state)
            if desc:
                sentences.append(desc)

        return " ".join(sentences)

    def _describe_object(self, obj: WorldObject, state: WorldState) -> Optional[str]:
        """Describe a single object's position/state."""
        name = object_name(obj)

        # Held by agent - skip here, will be mentioned in agent description
        if obj.held_by:
            return None

        # Inside container
        if obj.contained_in:
            container = state.objects.get(obj.contained_in)
            if container:
                return f"{name.capitalize()} is inside {object_name(container)}."
            return None

        # On a surface
        if obj.resting_on:
            surface = state.objects.get(obj.resting_on)
            if surface:
                return select_template(DESCRIPTION_TEMPLATES, {
                    "name": name,
                    "reference": object_name(surface),
                })
            return None

        # On the floor
        if obj.position[2] == 0:
            return f"{name.capitalize()} is on the floor."

        return f"{name.capitalize()} is at position {obj.position}."

    def _describe_agent(self, agent: Agent, state: WorldState) -> Optional[str]:
        """Describe an agent's position and what they're doing."""
        name = agent_name(agent)
        direction = DIRECTION_WORDS.get(agent.facing, "forward")

        # Find nearest object for reference
        nearest = None
        min_dist = float('inf')
        for obj in state.objects.values():
            if obj.held_by is not None:
                continue
            d = manhattan_distance(agent.position, obj.position)
            if d < min_dist:
                min_dist = d
                nearest = obj

        parts = []
        if nearest and min_dist <= 3:
            parts.append(f"{name} is near {object_name(nearest)}, facing {direction}")
        else:
            parts.append(f"{name} is in the room, facing {direction}")

        if agent.holding:
            held = state.objects.get(agent.holding)
            if held:
                parts.append(f"holding {object_name(held)}")

        return ". ".join(parts) + "."

    def describe_from_perspective(self, state: WorldState, agent_id: str,
                                   beliefs: BeliefState) -> str:
        """Describe what an agent BELIEVES the world looks like."""
        agent = state.agents.get(agent_id)
        if not agent:
            return ""

        sentences = [f"{agent_name(agent)} believes:"]

        for oid in beliefs.working.known_objects:
            obj = state.objects.get(oid)
            if not obj:
                continue
            believed_pos = beliefs.believes_position(oid)
            actual_pos = obj.position

            name = object_name(obj)
            if believed_pos is None:
                sentences.append(f"  {name} - location unknown")
            elif believed_pos != actual_pos:
                # False belief - describe believed position
                sentences.append(
                    f"  {name} is at {believed_pos} (actually at {actual_pos})")
            else:
                sentences.append(f"  {name} is at {believed_pos}")

        return "\n".join(sentences)
