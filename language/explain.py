"""Causal chain -> text: explain WHY something happened."""

from dataclasses import dataclass
from typing import List, Optional, Any

from world.simulator import WorldState, StateDiff
from world.actions import Action
from world.types import ActionType
from language.vocabulary import object_name, agent_name
from language.templates import CAUSAL_TEMPLATES, select_template


@dataclass
class CausalLink:
    cause: str       # description of the cause
    effect: str      # description of the effect
    mechanism: str   # "gravity", "collision", "support_removed", "action"


class Explainer:
    """Explains why things happened by building causal chains."""

    def build_causal_chain(self, diff: StateDiff, actions: dict,
                            state_before: WorldState) -> List[CausalLink]:
        """Build a chain of cause-effect relationships from a transition."""
        chain = []

        # Action -> direct effects
        for agent_id, action in actions.items():
            agent = state_before.agents.get(agent_id)
            if not agent:
                continue
            name = agent_name(agent)

            if action.action_type == ActionType.PUSH and action.target_id:
                obj = state_before.objects.get(action.target_id)
                if obj:
                    chain.append(CausalLink(
                        cause=f"{name} pushed {object_name(obj)}",
                        effect=f"{object_name(obj)} moved",
                        mechanism="action",
                    ))

            elif action.action_type == ActionType.PICK_UP and action.target_id:
                obj = state_before.objects.get(action.target_id)
                if obj and obj.resting_on:
                    chain.append(CausalLink(
                        cause=f"{name} picked up {object_name(obj)}",
                        effect=f"{object_name(obj)} is no longer on the surface",
                        mechanism="action",
                    ))

        # Falls caused by support removal
        for obj_id, old_pos, new_pos in diff.fell:
            obj = state_before.objects.get(obj_id)
            if not obj:
                continue
            name = object_name(obj)

            # Find what caused the fall
            cause = "it lost support"
            for sc_id, old_sup, new_sup in diff.support_changes:
                if sc_id == obj_id and old_sup and not new_sup:
                    old_surface = state_before.objects.get(old_sup)
                    if old_surface:
                        cause = f"{object_name(old_surface)} was moved"

            # Check if a push caused it
            for p_id, p_agent, p_from, p_to in diff.pushed:
                if p_id == obj.resting_on:
                    p_agent_obj = state_before.agents.get(p_agent)
                    if p_agent_obj:
                        pushed_obj = state_before.objects.get(p_id)
                        if pushed_obj:
                            cause = (f"{agent_name(p_agent_obj)} pushed "
                                     f"{object_name(pushed_obj)}")

            chain.append(CausalLink(
                cause=cause,
                effect=f"{name} fell",
                mechanism="gravity",
            ))

        return chain

    def explain_why(self, diff: StateDiff, actions: dict,
                     state_before: WorldState) -> str:
        """Generate a causal explanation of what happened."""
        chain = self.build_causal_chain(diff, actions, state_before)

        if not chain:
            return ""

        explanations = []
        for link in chain:
            result = select_template(CAUSAL_TEMPLATES, {
                "cause": link.cause,
                "effect": link.effect,
            })
            if result:
                explanations.append(result)

        return " ".join(explanations)

    def explain_state(self, obj_id: str, state: WorldState) -> str:
        """Explain why an object is in its current state."""
        obj = state.objects.get(obj_id)
        if not obj:
            return "Object not found."

        name = object_name(obj)
        explanations = []

        if obj.held_by:
            holder = state.agents.get(obj.held_by)
            if holder:
                explanations.append(
                    f"{name.capitalize()} is being held by {agent_name(holder)}.")

        if obj.contained_in:
            container = state.objects.get(obj.contained_in)
            if container:
                explanations.append(
                    f"{name.capitalize()} is inside {object_name(container)}"
                    f" because it was placed there.")

        if obj.resting_on:
            surface = state.objects.get(obj.resting_on)
            if surface:
                explanations.append(
                    f"{name.capitalize()} stays on {object_name(surface)}"
                    f" because {object_name(surface)} supports it.")
        elif obj.position[2] == 0 and not obj.held_by and not obj.contained_in:
            explanations.append(
                f"{name.capitalize()} is on the floor because"
                f" there is nothing supporting it above ground level.")

        return " ".join(explanations) if explanations else f"{name.capitalize()} is at {obj.position}."
