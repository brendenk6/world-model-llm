"""Interactive CLI for the World Model LLM.

Commands:
  describe           - Describe the current world state
  step <agent> <action> [args] - Execute an action
  what if <agent> <action> [args] - Counterfactual reasoning
  what does <agent> think about <object> - Theory of mind query
  why is <object> <state> - Causal explanation
  predict <n>        - Predict n steps forward using the neural model
  history            - Show recent events
  beliefs <agent>    - Show agent's beliefs
  reset              - Reset to a new random room
  help               - Show this help
  quit               - Exit
"""

import os
import sys
import shlex

from config import GRID_SIZE
from world.types import ActionType, Direction, ObjectType
from world.entities import (Agent, make_ball, make_table, make_cup,
                            make_box, make_shelf)
from world.simulator import WorldState, Simulator
from world.actions import Action
from agents.perception import FieldOfView, Observation
from agents.mind import BeliefState, TheoryOfMind
from language.describe import Describer
from language.narrate import Narrator
from language.explain import Explainer
from language.intent import IntentNarrator
from language.hypothetical import Hypothetical


# --- Parsing helpers ---

DIRECTION_MAP = {
    "north": Direction.NORTH, "n": Direction.NORTH,
    "south": Direction.SOUTH, "s": Direction.SOUTH,
    "east": Direction.EAST, "e": Direction.EAST,
    "west": Direction.WEST, "w": Direction.WEST,
    "up": Direction.UP, "u": Direction.UP,
    "down": Direction.DOWN, "d": Direction.DOWN,
}

ACTION_MAP = {
    "move": ActionType.MOVE, "walk": ActionType.MOVE, "go": ActionType.MOVE,
    "pick_up": ActionType.PICK_UP, "pickup": ActionType.PICK_UP,
    "grab": ActionType.PICK_UP, "take": ActionType.PICK_UP,
    "put_down": ActionType.PUT_DOWN, "putdown": ActionType.PUT_DOWN,
    "place": ActionType.PUT_DOWN, "drop": ActionType.PUT_DOWN,
    "push": ActionType.PUSH, "shove": ActionType.PUSH,
    "look": ActionType.LOOK,
    "wait": ActionType.WAIT,
}


class WorldModelChat:
    def __init__(self):
        self.simulator = None
        self.describer = Describer()
        self.narrator = Narrator()
        self.explainer = Explainer()
        self.intent_narrator = IntentNarrator()
        self.hypothetical = Hypothetical()
        self.fov = FieldOfView()
        self.toms = {}       # agent_id -> TheoryOfMind
        self.beliefs = {}    # agent_id -> BeliefState
        self.world_model = None
        self.mind_model = None
        self._load_models()
        self.reset()

    def _load_models(self):
        """Try to load trained neural models."""
        try:
            from learner.world_model import WorldModelNet
            path = os.path.join("checkpoints", "world_model.pt")
            if os.path.exists(path):
                self.world_model = WorldModelNet.load(path)
                print("[Loaded world model]")
        except Exception:
            pass

        try:
            from learner.mind_model import MindModelNet
            path = os.path.join("checkpoints", "mind_model.pt")
            if os.path.exists(path):
                self.mind_model = MindModelNet.load(path)
                print("[Loaded mind model]")
        except Exception:
            pass

    def reset(self):
        """Create a default room with some objects and agents."""
        state = WorldState()

        # A table in the center
        table = make_table("brown", (3, 3, 0), "brown table")
        state.add_object(table)

        # A ball on the table (table top is at z=1, so ball sits at z=1)
        ball = make_ball("red", (4, 4, 1), "red ball")
        ball.resting_on = table.id
        state.add_object(ball)

        # A box near the east wall
        box = make_box("brown", (8, 5, 0), "brown box")
        state.add_object(box)

        # A cup on the floor
        cup = make_cup("white", (2, 7, 0), "white cup")
        state.add_object(cup)

        # Alice next to the table (reach=3 to interact with tabletop objects)
        alice = Agent(id="alice", position=(2, 4, 0), name="Alice",
                      facing=Direction.EAST, reach=3)
        state.add_agent(alice)

        # Bob near the box
        bob = Agent(id="bob", position=(8, 8, 0), name="Bob",
                    facing=Direction.WEST, reach=3)
        state.add_agent(bob)

        self.simulator = Simulator(state)

        # Initialize beliefs and theory of mind
        agent_ids = list(state.agents.keys())
        self.beliefs = {}
        self.toms = {}
        for aid in agent_ids:
            self.beliefs[aid] = BeliefState(aid)
            others = [oid for oid in agent_ids if oid != aid]
            self.toms[aid] = TheoryOfMind(aid, others)

        # Initial observations
        self._update_observations()

    def _update_observations(self):
        """Update all agents' observations and beliefs."""
        state = self.simulator.state
        for aid in state.agents:
            obs = self.fov.observe(state, aid)
            self.beliefs[aid].update(obs)
            self.toms[aid].update_all(state, obs)

    def _find_object_by_name(self, name: str):
        """Find an object by partial name match."""
        name_lower = name.lower().strip()
        for oid, obj in self.simulator.state.objects.items():
            if name_lower in obj.name.lower():
                return oid
        # Try matching by type
        for oid, obj in self.simulator.state.objects.items():
            type_name = obj.object_type.name.lower()
            if name_lower in type_name:
                return oid
        return None

    def _find_agent_by_name(self, name: str):
        """Find an agent by name."""
        name_lower = name.lower().strip()
        for aid, agent in self.simulator.state.agents.items():
            if name_lower in agent.name.lower() or name_lower == aid:
                return aid
        return None

    def _parse_action(self, agent_id: str, parts: list) -> Action:
        """Parse action words into an Action object."""
        if not parts:
            return Action(agent_id, ActionType.WAIT)

        action_word = parts[0].lower()
        action_type = ACTION_MAP.get(action_word)
        if action_type is None:
            raise ValueError(f"Unknown action: {action_word}")

        direction = None
        target_id = None

        remaining = parts[1:]

        if action_type == ActionType.MOVE:
            if remaining:
                direction = DIRECTION_MAP.get(remaining[0].lower())
                if direction is None:
                    raise ValueError(f"Unknown direction: {remaining[0]}")
            else:
                direction = Direction.NORTH

        elif action_type == ActionType.PICK_UP:
            if remaining:
                target_name = " ".join(remaining)
                target_id = self._find_object_by_name(target_name)
                if target_id is None:
                    raise ValueError(f"Can't find object: {target_name}")

        elif action_type == ActionType.PUT_DOWN:
            if remaining:
                # Check for "in <container>" pattern
                if remaining[0].lower() == "in" and len(remaining) > 1:
                    container_name = " ".join(remaining[1:])
                    target_id = self._find_object_by_name(container_name)
                else:
                    direction = DIRECTION_MAP.get(remaining[0].lower())

        elif action_type == ActionType.PUSH:
            if len(remaining) >= 2:
                # "push <object> <direction>"
                obj_parts = remaining[:-1]
                dir_word = remaining[-1]
                target_name = " ".join(obj_parts)
                target_id = self._find_object_by_name(target_name)
                direction = DIRECTION_MAP.get(dir_word.lower())
                if target_id is None:
                    raise ValueError(f"Can't find object: {target_name}")
                if direction is None:
                    raise ValueError(f"Unknown direction: {dir_word}")

        elif action_type == ActionType.LOOK:
            if remaining:
                direction = DIRECTION_MAP.get(remaining[0].lower())

        return Action(agent_id, action_type, target_id=target_id,
                      direction=direction)

    def handle_input(self, user_input: str) -> str:
        """Process user input and return response."""
        user_input = user_input.strip()
        if not user_input:
            return ""

        lower = user_input.lower()

        if lower in ("help", "?"):
            return self._help()
        elif lower in ("quit", "exit", "q"):
            return "QUIT"
        elif lower == "reset":
            self.reset()
            return "Room reset.\n" + self.describer.describe_state(
                self.simulator.state)
        elif lower == "describe":
            return self.describer.describe_state(self.simulator.state)
        elif lower == "history":
            return self._show_history()
        elif lower.startswith("beliefs "):
            agent_name = lower[8:].strip()
            return self._show_beliefs(agent_name)
        elif lower.startswith("step "):
            return self._handle_step(user_input[5:])
        elif lower.startswith("what if "):
            return self._handle_what_if(user_input[8:])
        elif lower.startswith("what does "):
            return self._handle_tom_query(user_input[10:])
        elif lower.startswith("why "):
            return self._handle_why(user_input[4:])
        elif lower.startswith("predict "):
            return self._handle_predict(user_input[8:])
        elif lower.startswith("explain "):
            return self._handle_explain(user_input[8:])
        else:
            return (f"Unknown command. Type 'help' for available commands.")

    def _help(self) -> str:
        return """Commands:
  describe                        - Describe the current world state
  step <agent> <action> [args]    - Execute an action
    Actions: move/walk <dir>, pick_up/grab <obj>, put_down/drop [in <obj>|<dir>],
             push <obj> <dir>, look [<dir>], wait
    Directions: north/n, south/s, east/e, west/w, up/u, down/d
  what if <agent> <action> [args] - Counterfactual reasoning
  what does <agent> think about <object> - Theory of mind query
  beliefs <agent>                 - Show agent's current beliefs
  explain <object>                - Explain why an object is where it is
  why <description>               - Explain last event
  predict <n>                     - Predict n steps using neural model
  history                         - Show recent events
  reset                           - Reset to a new room
  quit                            - Exit"""

    def _handle_step(self, args_str: str) -> str:
        """Parse and execute: step <agent> <action> [args]"""
        try:
            parts = args_str.strip().split()
            if len(parts) < 2:
                return "Usage: step <agent> <action> [args]"

            agent_name_str = parts[0]
            agent_id = self._find_agent_by_name(agent_name_str)
            if agent_id is None:
                return f"Agent '{agent_name_str}' not found."

            action = self._parse_action(agent_id, parts[1:])

            # Other agents wait
            actions = {}
            for aid in self.simulator.state.agents:
                if aid == agent_id:
                    actions[aid] = action
                else:
                    actions[aid] = Action(aid, ActionType.WAIT)

            new_state, diff = self.simulator.step(actions)
            self._update_observations()

            # Narrate
            transition = self.simulator.history[-1]
            narration = self.narrator.narrate_transition(transition)

            # Add causal explanation if something interesting happened
            if diff.fell or diff.support_changes or diff.containment_changes:
                explanation = self.explainer.explain_why(
                    diff, actions, transition.state_before)
                if explanation:
                    narration += " " + explanation

            return narration if narration.strip() else "Nothing happened."

        except ValueError as e:
            return f"Error: {e}"

    def _handle_what_if(self, args_str: str) -> str:
        """Handle: what if <agent> <action> [args]"""
        try:
            parts = args_str.strip().split()
            if len(parts) < 2:
                return "Usage: what if <agent> <action> [args]"

            agent_name_str = parts[0]
            agent_id = self._find_agent_by_name(agent_name_str)
            if agent_id is None:
                return f"Agent '{agent_name_str}' not found."

            alt_action = self._parse_action(agent_id, parts[1:])

            # Current actions: everyone waits
            actual_actions = {aid: Action(aid, ActionType.WAIT)
                              for aid in self.simulator.state.agents}

            return self.hypothetical.what_if(
                self.simulator.state, actual_actions, alt_action)

        except ValueError as e:
            return f"Error: {e}"

    def _handle_tom_query(self, args_str: str) -> str:
        """Handle: what does <agent> think about <object>"""
        # Parse "alice think about ball"
        lower = args_str.lower()
        if "think about" not in lower and "believe about" not in lower:
            return "Usage: what does <agent> think about <object>"

        if "think about" in lower:
            parts = lower.split("think about")
        else:
            parts = lower.split("believe about")

        agent_name_str = parts[0].strip()
        object_name_str = parts[1].strip()

        agent_id = self._find_agent_by_name(agent_name_str)
        if agent_id is None:
            return f"Agent '{agent_name_str}' not found."

        obj_id = self._find_object_by_name(object_name_str)
        if obj_id is None:
            return f"Object '{object_name_str}' not found."

        # First person belief
        belief_text = self.intent_narrator.narrate_belief(
            agent_id, obj_id, self.simulator.state, self.beliefs[agent_id])

        # Theory of mind from other agents' perspectives
        tom_parts = [belief_text]
        for other_id, tom in self.toms.items():
            if other_id == agent_id:
                continue
            tom_text = self.intent_narrator.narrate_theory_of_mind(
                tom, obj_id, agent_id, self.simulator.state)
            if tom_text:
                tom_parts.append(tom_text)

        return "\n".join(tom_parts)

    def _handle_explain(self, args_str: str) -> str:
        """Handle: explain <object>"""
        obj_id = self._find_object_by_name(args_str.strip())
        if obj_id is None:
            return f"Object '{args_str.strip()}' not found."
        return self.explainer.explain_state(obj_id, self.simulator.state)

    def _handle_why(self, args_str: str) -> str:
        """Explain why the last event happened."""
        if not self.simulator.history:
            return "Nothing has happened yet."

        last = self.simulator.history[-1]
        explanation = self.explainer.explain_why(
            last.diff, last.actions, last.state_before)
        return explanation if explanation else "No causal explanation available."

    def _handle_predict(self, args_str: str) -> str:
        """Predict n steps forward using the neural world model."""
        if self.world_model is None:
            return "World model not loaded. Train with phase1_physics.py first."

        try:
            n_steps = int(args_str.strip())
        except ValueError:
            return "Usage: predict <number_of_steps>"

        from learner.encoding import StateEncoder
        import torch

        encoder = StateEncoder()
        current_state = encoder.encode_state(self.simulator.state)

        # Predict with WAIT actions (what happens naturally)
        wait_action = torch.zeros(16)
        wait_action[5] = 1.0  # WAIT is index 5

        states = self.world_model.predict_trajectory(
            current_state, wait_action.unsqueeze(0).expand(n_steps, -1))

        positions = encoder.decode_positions(states[-1], self.simulator.state)

        lines = [f"Predicted state after {n_steps} steps:"]
        for oid, pos in positions.items():
            obj = self.simulator.state.objects.get(oid)
            if obj:
                from language.vocabulary import object_name as get_name
                lines.append(f"  {get_name(obj)}: {pos}")

        return "\n".join(lines)

    def _show_history(self) -> str:
        """Show recent events."""
        if not self.simulator.history:
            return "Nothing has happened yet."

        lines = []
        for i, t in enumerate(self.simulator.history[-10:]):
            narration = self.narrator.narrate_transition(t)
            if narration.strip():
                lines.append(f"  Step {t.state_after.tick}: {narration}")

        return "\n".join(lines) if lines else "No notable events."

    def _show_beliefs(self, agent_name_str: str) -> str:
        """Show what an agent believes."""
        agent_id = self._find_agent_by_name(agent_name_str)
        if agent_id is None:
            return f"Agent '{agent_name_str}' not found."

        return self.describer.describe_from_perspective(
            self.simulator.state, agent_id, self.beliefs[agent_id])


def main():
    print("=" * 60)
    print("  World Model LLM - Interactive CLI")
    print("  Type 'help' for commands, 'quit' to exit")
    print("=" * 60)
    print()

    chat = WorldModelChat()
    print(chat.handle_input("describe"))
    print()

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        response = chat.handle_input(user_input)
        if response == "QUIT":
            print("Goodbye!")
            break

        print(response)
        print()


if __name__ == "__main__":
    main()
