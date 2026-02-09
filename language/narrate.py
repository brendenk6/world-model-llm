"""(state_before, action, state_after) -> text narration.

This is the core language module. Every verb maps to a StateDiff field.
"""

from typing import Dict, List, Optional

from world.simulator import WorldState, StateDiff, Transition
from world.actions import Action
from world.types import ActionType
from language.vocabulary import (object_name, agent_name, ACTION_VERBS,
                                  DIRECTION_WORDS, DIRECTION_PREPOSITIONS)
from language.describe import Describer


class Narrator:
    """Converts state transitions to natural language narration."""

    def __init__(self):
        self.describer = Describer()

    def narrate_action(self, action: Action, state: WorldState) -> Optional[str]:
        """Narrate an agent's action."""
        agent = state.agents.get(action.agent_id)
        if not agent:
            return None

        name = agent_name(agent)
        verbs = ACTION_VERBS.get(action.action_type, ["acted"])
        verb = verbs[0]

        if action.action_type == ActionType.MOVE:
            if action.direction:
                direction = DIRECTION_WORDS.get(action.direction, "somewhere")
                return f"{name} walked {direction}."
            return None

        elif action.action_type == ActionType.PICK_UP:
            if action.target_id:
                obj = state.objects.get(action.target_id)
                if obj:
                    # Check where it was
                    if obj.resting_on:
                        surface = state.objects.get(obj.resting_on)
                        if surface:
                            return (f"{name} {verb} {object_name(obj)} "
                                    f"from {object_name(surface)}.")
                    if obj.contained_in:
                        container = state.objects.get(obj.contained_in)
                        if container:
                            return (f"{name} {verb} {object_name(obj)} "
                                    f"from {object_name(container)}.")
                    return f"{name} {verb} {object_name(obj)}."
            return None

        elif action.action_type == ActionType.PUT_DOWN:
            held_id = agent.holding
            if held_id:
                obj = state.objects.get(held_id)
                if obj:
                    if action.target_id:
                        container = state.objects.get(action.target_id)
                        if container:
                            return (f"{name} {verb} {object_name(obj)} "
                                    f"in {object_name(container)}.")
                    if action.direction:
                        direction = DIRECTION_PREPOSITIONS.get(
                            action.direction, "nearby")
                        return f"{name} {verb} {object_name(obj)} {direction}."
                    return f"{name} {verb} {object_name(obj)}."
            return None

        elif action.action_type == ActionType.PUSH:
            if action.target_id and action.direction:
                obj = state.objects.get(action.target_id)
                if obj:
                    direction = DIRECTION_WORDS.get(action.direction, "")
                    return f"{name} {verb} {object_name(obj)} {direction}."
            return None

        elif action.action_type == ActionType.LOOK:
            if action.direction:
                direction = DIRECTION_WORDS.get(action.direction, "around")
                return f"{name} looked {direction}."
            return f"{name} looked around."

        elif action.action_type == ActionType.WAIT:
            return None  # Don't narrate waiting

        return None

    def narrate_diff(self, diff: StateDiff, state_after: WorldState) -> List[str]:
        """Narrate the physics consequences of actions."""
        sentences = []

        # Narrate falls
        for obj_id, old_pos, new_pos in diff.fell:
            obj = state_after.objects.get(obj_id)
            if not obj:
                continue
            name = object_name(obj)
            if new_pos[2] == 0:
                sentences.append(f"{name.capitalize()} fell to the floor.")
            else:
                # Fell onto something
                if obj.resting_on:
                    surface = state_after.objects.get(obj.resting_on)
                    if surface:
                        sentences.append(
                            f"{name.capitalize()} fell onto {object_name(surface)}.")
                        continue
                sentences.append(f"{name.capitalize()} fell.")

        # Narrate containment changes
        for obj_id, old_cont, new_cont in diff.containment_changes:
            obj = state_after.objects.get(obj_id)
            if not obj:
                continue
            name = object_name(obj)
            if old_cont and not new_cont:
                old_container = state_after.objects.get(old_cont)
                if old_container:
                    sentences.append(
                        f"{name.capitalize()} was removed from {object_name(old_container)}.")
            elif not old_cont and new_cont:
                new_container = state_after.objects.get(new_cont)
                if new_container:
                    sentences.append(
                        f"{name.capitalize()} was placed in {object_name(new_container)}.")

        return sentences

    def _action_succeeded(self, action, transition) -> bool:
        """Check if an action actually had an effect by examining state change."""
        diff = transition.diff
        before = transition.state_before
        after = transition.state_after

        if action.action_type == ActionType.WAIT:
            return True
        if action.action_type == ActionType.LOOK:
            return True
        if action.action_type == ActionType.MOVE:
            agent_b = before.agents.get(action.agent_id)
            agent_a = after.agents.get(action.agent_id)
            return agent_b and agent_a and agent_b.position != agent_a.position
        if action.action_type == ActionType.PICK_UP:
            return any(p[0] == action.target_id for p in diff.picked_up)
        if action.action_type == ActionType.PUT_DOWN:
            return any(p[0] for p in diff.put_down)
        if action.action_type == ActionType.PUSH:
            return any(p[0] == action.target_id for p in diff.pushed)
        return True

    def narrate_transition(self, transition: Transition) -> str:
        """Full narration of a single transition."""
        sentences = []

        # Narrate each agent's action (only if it succeeded)
        for agent_id, action in sorted(transition.actions.items()):
            if not self._action_succeeded(action, transition):
                continue
            narration = self.narrate_action(action, transition.state_before)
            if narration:
                sentences.append(narration)

        # Narrate physics consequences
        physics_narration = self.narrate_diff(transition.diff, transition.state_after)
        sentences.extend(physics_narration)

        return " ".join(sentences)

    def narrate_episode(self, trajectory: List[Transition]) -> str:
        """Narrate a full episode."""
        if not trajectory:
            return ""

        paragraphs = []

        # Opening description
        opening = self.describer.describe_state(trajectory[0].state_before)
        paragraphs.append(opening)

        # Narrate each step
        for t in trajectory:
            narration = self.narrate_transition(t)
            if narration.strip():
                paragraphs.append(narration)

        return "\n".join(paragraphs)
