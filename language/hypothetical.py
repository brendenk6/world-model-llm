"""Counterfactual simulation -> text: 'what if' reasoning."""

from world.simulator import WorldState, Simulator
from world.actions import Action
from world.types import ActionType
from language.vocabulary import object_name, agent_name, ACTION_VERBS
from language.narrate import Narrator
from language.templates import HYPOTHETICAL_TEMPLATES, select_template


class Hypothetical:
    """Generates counterfactual text by forking the simulator."""

    def __init__(self):
        self.narrator = Narrator()

    def what_if(self, state: WorldState, actual_actions: dict,
                alt_action: Action) -> str:
        """Compare actual outcome with alternative action outcome."""
        # Run actual scenario
        actual_sim = Simulator(state.copy())
        actual_state, actual_diff = actual_sim.step(actual_actions)

        # Run alternative scenario
        alt_actions = dict(actual_actions)
        alt_actions[alt_action.agent_id] = alt_action
        alt_sim = Simulator(state.copy())
        alt_state, alt_diff = alt_sim.step(alt_actions)

        # Describe differences
        agent = state.agents.get(alt_action.agent_id)
        if not agent:
            return ""

        name = agent_name(agent)
        alt_verb = ACTION_VERBS.get(alt_action.action_type, ["done something"])[0]

        # Build alt_action description
        if alt_action.action_type == ActionType.PUSH and alt_action.target_id:
            target = state.objects.get(alt_action.target_id)
            alt_desc = f"{alt_verb} {object_name(target)}" if target else alt_verb
        elif alt_action.action_type == ActionType.PICK_UP and alt_action.target_id:
            target = state.objects.get(alt_action.target_id)
            alt_desc = f"{alt_verb} {object_name(target)}" if target else alt_verb
        elif alt_action.action_type == ActionType.MOVE and alt_action.direction:
            from language.vocabulary import DIRECTION_WORDS
            alt_desc = f"walked {DIRECTION_WORDS.get(alt_action.direction, '')}"
        else:
            alt_desc = alt_verb

        # Find differences between actual and alt outcomes
        consequences = []

        # Object position changes
        for oid, obj in alt_state.objects.items():
            actual_obj = actual_state.objects.get(oid)
            if actual_obj and obj.position != actual_obj.position:
                consequences.append(
                    f"{object_name(obj)} would be at a different position")

        # Falls in alt but not actual
        alt_fell_ids = {f[0] for f in alt_diff.fell}
        actual_fell_ids = {f[0] for f in actual_diff.fell}
        for obj_id in alt_fell_ids - actual_fell_ids:
            obj = alt_state.objects.get(obj_id)
            if obj:
                consequences.append(f"{object_name(obj)} would have fallen")

        for obj_id in actual_fell_ids - alt_fell_ids:
            obj = actual_state.objects.get(obj_id)
            if obj:
                consequences.append(
                    f"{object_name(obj)} would not have fallen")

        if not consequences:
            return f"If {name} had {alt_desc} instead, nothing different would have happened."

        consequence_text = " and ".join(consequences)
        return select_template(HYPOTHETICAL_TEMPLATES, {
            "agent": name,
            "alt_action": alt_desc,
            "condition": f"{name} had {alt_desc} instead",
            "consequence": consequence_text,
        }) or f"If {name} had {alt_desc} instead, {consequence_text}."
