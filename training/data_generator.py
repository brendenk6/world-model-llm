"""Lazy episode generation for training data.

Generates transitions on-the-fly from the simulator, never storing
the full dataset in memory.
"""

import random
from dataclasses import dataclass
from typing import List, Dict, Iterator, Optional

import torch
from torch.utils.data import IterableDataset

from config import (MAX_OBJECTS, MAX_AGENTS, MAX_EPISODE_LENGTH,
                    GRID_SIZE, COLORS)
from world.types import ObjectType, ActionType, Direction, Material
from world.entities import (WorldObject, Agent, ObjectProperties,
                            make_ball, make_table, make_cup, make_box, make_shelf)
from world.simulator import WorldState, Simulator, Transition
from world.actions import Action
from learner.encoding import StateEncoder


# Factory functions by type
OBJECT_FACTORIES = {
    ObjectType.BALL: make_ball,
    ObjectType.TABLE: make_table,
    ObjectType.CUP: make_cup,
    ObjectType.BOX: make_box,
    ObjectType.SHELF: make_shelf,
}

MOVABLE_TYPES = [ObjectType.BALL, ObjectType.CUP, ObjectType.BOX]
STATIC_TYPES = [ObjectType.TABLE, ObjectType.SHELF]
AGENT_NAMES = ["Alice", "Bob"]


class EpisodeGenerator:
    """Generates random episodes from the simulator."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._seed_counter = seed

    def _next_seed(self) -> int:
        self._seed_counter += 1
        return self._seed_counter

    def random_initial_state(self) -> WorldState:
        """Create a random but valid initial world state."""
        state = WorldState()

        # Place 1-2 static objects (tables/shelves) on the floor
        n_static = self.rng.randint(1, 2)
        placed_positions = set()

        for _ in range(n_static):
            obj_type = self.rng.choice(STATIC_TYPES)
            color = self.rng.choice(COLORS)
            factory = OBJECT_FACTORIES[obj_type]
            obj = factory(color)
            # Find a valid position on the floor
            pos = self._find_free_position(placed_positions, obj.properties.size)
            if pos is None:
                continue
            obj.position = pos
            state.add_object(obj)
            # Mark cells as occupied
            for dx in range(obj.properties.size[0]):
                for dy in range(obj.properties.size[1]):
                    for dz in range(obj.properties.size[2]):
                        placed_positions.add((pos[0]+dx, pos[1]+dy, pos[2]+dz))

        # Place 2-5 movable objects
        n_movable = self.rng.randint(2, 5)
        for _ in range(n_movable):
            obj_type = self.rng.choice(MOVABLE_TYPES)
            color = self.rng.choice(COLORS)
            factory = OBJECT_FACTORIES[obj_type]
            obj = factory(color)

            # Sometimes place on a surface
            surfaces = [o for o in state.objects.values()
                        if o.properties and o.properties.is_surface]
            if surfaces and self.rng.random() < 0.5:
                surface = self.rng.choice(surfaces)
                s_size = surface.properties.size
                top_z = surface.position[2] + s_size[2]
                sx = surface.position[0] + self.rng.randint(0, max(0, s_size[0] - 1))
                sy = surface.position[1] + self.rng.randint(0, max(0, s_size[1] - 1))
                pos = (sx, sy, top_z)
                if pos not in placed_positions:
                    obj.position = pos
                    obj.resting_on = surface.id
                else:
                    obj.position = self._find_free_floor_position(placed_positions) or (0, 0, 0)
            else:
                obj.position = self._find_free_floor_position(placed_positions) or (0, 0, 0)

            state.add_object(obj)
            placed_positions.add(obj.position)

        # Place 1-2 agents
        n_agents = self.rng.randint(1, min(2, MAX_AGENTS))
        for i in range(n_agents):
            pos = self._find_free_floor_position(placed_positions) or (0, 0, 0)
            agent = Agent(
                position=pos,
                name=AGENT_NAMES[i] if i < len(AGENT_NAMES) else f"Agent{i}",
                facing=self.rng.choice(list(Direction)),
            )
            state.add_agent(agent)
            placed_positions.add(pos)

        return state

    def _find_free_position(self, occupied: set,
                             size: tuple = (1, 1, 1)) -> Optional[tuple]:
        """Find a free position on the floor for an object of given size."""
        for _ in range(50):  # max attempts
            x = self.rng.randint(0, GRID_SIZE[0] - size[0])
            y = self.rng.randint(0, GRID_SIZE[1] - size[1])
            pos = (x, y, 0)
            cells = []
            for dx in range(size[0]):
                for dy in range(size[1]):
                    for dz in range(size[2]):
                        cells.append((x+dx, y+dy, dz))
            if not any(c in occupied for c in cells):
                return pos
        return None

    def _find_free_floor_position(self, occupied: set) -> Optional[tuple]:
        """Find a free floor position (1x1x1)."""
        return self._find_free_position(occupied, (1, 1, 1))

    def random_action(self, state: WorldState, agent_id: str) -> Action:
        """Generate a random valid action for an agent."""
        agent = state.agents[agent_id]
        action_type = self.rng.choice(list(ActionType))

        if action_type == ActionType.MOVE:
            direction = self.rng.choice(
                [Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST])
            return Action(agent_id, ActionType.MOVE, direction=direction)

        elif action_type == ActionType.PICK_UP:
            # Find nearby movable objects
            reachable = []
            for oid, obj in state.objects.items():
                if (obj.properties and obj.properties.is_movable
                        and obj.held_by is None
                        and self._manhattan(agent.position, obj.position) <= agent.reach):
                    reachable.append(oid)
            if reachable and agent.holding is None:
                return Action(agent_id, ActionType.PICK_UP,
                              target_id=self.rng.choice(reachable))
            return Action(agent_id, ActionType.WAIT)

        elif action_type == ActionType.PUT_DOWN:
            if agent.holding:
                direction = self.rng.choice(
                    [Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST])
                # Sometimes put into a container
                containers = [oid for oid, obj in state.objects.items()
                              if (obj.properties and obj.properties.is_container
                                  and self._manhattan(agent.position, obj.position) <= agent.reach)]
                if containers and self.rng.random() < 0.3:
                    return Action(agent_id, ActionType.PUT_DOWN,
                                  target_id=self.rng.choice(containers))
                return Action(agent_id, ActionType.PUT_DOWN, direction=direction)
            return Action(agent_id, ActionType.WAIT)

        elif action_type == ActionType.PUSH:
            reachable = []
            for oid, obj in state.objects.items():
                if (obj.properties and obj.properties.is_movable
                        and obj.held_by is None
                        and self._manhattan(agent.position, obj.position) <= agent.reach):
                    reachable.append(oid)
            if reachable:
                direction = self.rng.choice(
                    [Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST])
                return Action(agent_id, ActionType.PUSH,
                              target_id=self.rng.choice(reachable),
                              direction=direction)
            return Action(agent_id, ActionType.WAIT)

        elif action_type == ActionType.LOOK:
            direction = self.rng.choice(list(Direction))
            return Action(agent_id, ActionType.LOOK, direction=direction)

        else:  # WAIT
            return Action(agent_id, ActionType.WAIT)

    def _manhattan(self, a, b):
        return sum(abs(x - y) for x, y in zip(a, b))

    def generate_episode(self, max_steps: int = MAX_EPISODE_LENGTH
                         ) -> List[Transition]:
        """Generate a single episode with random actions."""
        state = self.random_initial_state()
        sim = Simulator(state)
        trajectory = []

        for _ in range(max_steps):
            actions = {}
            for agent_id in sim.state.agents:
                actions[agent_id] = self.random_action(sim.state, agent_id)
            new_state, diff = sim.step(actions)
            trajectory.append(sim.history[-1])

        return trajectory


class TransitionDataset(IterableDataset):
    """Generates transitions lazily. Never stores full dataset in memory."""

    def __init__(self, n_transitions: int, seed: int = 42):
        super().__init__()
        self.n = n_transitions
        self.seed = seed
        self.encoder = StateEncoder()

    def __iter__(self) -> Iterator:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            seed = self.seed + worker_info.id
            per_worker = self.n // worker_info.num_workers
        else:
            seed = self.seed
            per_worker = self.n

        generator = EpisodeGenerator(seed)
        episode = []
        generated = 0

        while generated < per_worker:
            if not episode:
                episode = generator.generate_episode()

            transition = episode.pop(0)
            state_tensor = self.encoder.encode_state(transition.state_before)
            action_tensor = self.encoder.encode_actions(
                transition.actions, transition.state_before)
            next_state_tensor = self.encoder.encode_state(transition.state_after)

            yield state_tensor, action_tensor, next_state_tensor
            generated += 1


class BeliefDataset(IterableDataset):
    """Generates observation sequences with belief labels for mind model training.

    Mixes three scenario types:
    - 40% simple tracking (belief matches reality)
    - 40% false belief / Sally-Anne (object moves while agent looks away)
    - 20% re-observation (agent sees object again after stale belief)
    """

    def __init__(self, n_sequences: int, seq_length: int = 20, seed: int = 42):
        super().__init__()
        self.n = n_sequences
        self.seq_length = seq_length
        self.seed = seed
        self.encoder = StateEncoder()

    def _build_belief_target(self, belief, state, sorted_obj_ids):
        """Build belief target tensor from a BeliefState."""
        belief_positions = []
        for oid in sorted_obj_ids:
            pos = belief.believes_position(oid)
            if pos is not None:
                belief_positions.append([
                    pos[0] / max(1, GRID_SIZE[0] - 1),
                    pos[1] / max(1, GRID_SIZE[1] - 1),
                    pos[2] / max(1, GRID_SIZE[2] - 1),
                ])
            else:
                belief_positions.append([-1.0, -1.0, -1.0])
        while len(belief_positions) < MAX_OBJECTS:
            belief_positions.append([-1.0, -1.0, -1.0])
        return torch.tensor(belief_positions[:MAX_OBJECTS], dtype=torch.float32)

    def _pad_obs(self, obs_tensors):
        """Pad observation sequence to seq_length."""
        while len(obs_tensors) < self.seq_length:
            obs_tensors.append(torch.zeros(STATE_DIM))
        return torch.stack(obs_tensors[:self.seq_length])

    def _generate_false_belief(self, rng, fov, encoder):
        """Generate a Sally-Anne style false belief scenario.

        Pattern: agent sees object for N steps, turns away, object moves,
        agent observes N more steps without seeing the object.
        Target: agent's belief = stale (original) position.
        """
        from agents.mind import BeliefState
        from world.entities import make_ball, make_box, Agent
        from world.types import Direction

        state = WorldState()

        # Random object position and agent position/facing so agent can see it
        obj_x = rng.randint(2, 7)
        obj_y = rng.randint(2, 7)
        obj_pos = (obj_x, obj_y, 0)

        ball = make_ball(rng.choice(COLORS), obj_pos)
        state.add_object(ball)

        # Sometimes add a second object that stays put (distractor)
        if rng.random() < 0.5:
            dist_x = rng.randint(0, 9)
            dist_y = rng.randint(0, 9)
            if (dist_x, dist_y) != (obj_x, obj_y):
                distractor = make_ball(rng.choice(COLORS), (dist_x, dist_y, 0))
                state.add_object(distractor)

        # Place agent facing toward the object
        direction_choices = [
            (obj_x - 2, obj_y, Direction.EAST),
            (obj_x + 2, obj_y, Direction.WEST),
            (obj_x, obj_y - 2, Direction.NORTH),
            (obj_x, obj_y + 2, Direction.SOUTH),
        ]
        valid = [(x, y, d) for x, y, d in direction_choices
                 if 0 <= x <= 9 and 0 <= y <= 9]
        ax, ay, facing = rng.choice(valid)

        agent = Agent(id='observer', position=(ax, ay, 0), name='Observer',
                      facing=facing)
        state.add_agent(agent)

        belief = BeliefState('observer')
        obs_tensors = []

        # Phase 1: Agent sees the object (5-10 steps)
        see_steps = rng.randint(5, min(10, self.seq_length // 2))
        for t in range(see_steps):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Agent turns away (opposite direction)
        opposites = {
            Direction.NORTH: Direction.SOUTH, Direction.SOUTH: Direction.NORTH,
            Direction.EAST: Direction.WEST, Direction.WEST: Direction.EAST,
        }
        state.agents['observer'].facing = opposites.get(facing, Direction.NORTH)

        # Move the object to a new position (agent can't see this)
        new_x = rng.randint(0, 9)
        new_y = rng.randint(0, 9)
        while (new_x, new_y) == (obj_x, obj_y) or (new_x, new_y) == (ax, ay):
            new_x = rng.randint(0, 9)
            new_y = rng.randint(0, 9)
        ball.position = (new_x, new_y, 0)

        # Phase 2: Agent observes but doesn't see the moved object
        blind_steps = self.seq_length - see_steps
        for t in range(see_steps, see_steps + blind_steps):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Target: the STALE belief (original position), not actual
        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        obs_sequence = self._pad_obs(obs_tensors)
        belief_target = self._build_belief_target(belief, state, sorted_obj_ids)

        return obs_sequence, belief_target

    def _generate_tracking(self, rng, fov, encoder):
        """Generate a simple tracking scenario where belief matches reality."""
        from agents.mind import BeliefState
        from world.entities import make_ball, Agent
        from world.types import Direction

        state = WorldState()

        # Object in view the whole time
        obj_x = rng.randint(2, 7)
        obj_y = rng.randint(2, 7)
        ball = make_ball(rng.choice(COLORS), (obj_x, obj_y, 0))
        state.add_object(ball)

        # Agent facing toward object
        direction_choices = [
            (obj_x - 2, obj_y, Direction.EAST),
            (obj_x + 2, obj_y, Direction.WEST),
            (obj_x, obj_y - 2, Direction.NORTH),
            (obj_x, obj_y + 2, Direction.SOUTH),
        ]
        valid = [(x, y, d) for x, y, d in direction_choices
                 if 0 <= x <= 9 and 0 <= y <= 9]
        ax, ay, facing = rng.choice(valid)

        agent = Agent(id='observer', position=(ax, ay, 0), name='Observer',
                      facing=facing)
        state.add_agent(agent)

        belief = BeliefState('observer')
        obs_tensors = []

        # Agent watches the whole time - belief should match reality
        for t in range(self.seq_length):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        obs_sequence = self._pad_obs(obs_tensors)
        belief_target = self._build_belief_target(belief, state, sorted_obj_ids)

        return obs_sequence, belief_target

    def _generate_reobserve(self, rng, fov, encoder):
        """Object moves while agent looks away, then agent looks back.
        Belief should update to actual position."""
        from agents.mind import BeliefState
        from world.entities import make_ball, Agent
        from world.types import Direction

        state = WorldState()

        obj_x = rng.randint(2, 7)
        obj_y = rng.randint(2, 7)
        ball = make_ball(rng.choice(COLORS), (obj_x, obj_y, 0))
        state.add_object(ball)

        direction_choices = [
            (obj_x - 2, obj_y, Direction.EAST),
            (obj_x + 2, obj_y, Direction.WEST),
            (obj_x, obj_y - 2, Direction.NORTH),
            (obj_x, obj_y + 2, Direction.SOUTH),
        ]
        valid = [(x, y, d) for x, y, d in direction_choices
                 if 0 <= x <= 9 and 0 <= y <= 9]
        ax, ay, facing = rng.choice(valid)

        agent = Agent(id='observer', position=(ax, ay, 0), name='Observer',
                      facing=facing)
        state.add_agent(agent)

        opposites = {
            Direction.NORTH: Direction.SOUTH, Direction.SOUTH: Direction.NORTH,
            Direction.EAST: Direction.WEST, Direction.WEST: Direction.EAST,
        }

        belief = BeliefState('observer')
        obs_tensors = []
        third = self.seq_length // 3

        # Phase 1: see object
        for t in range(third):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Turn away, move object
        state.agents['observer'].facing = opposites.get(facing, Direction.NORTH)
        new_x = rng.randint(0, 9)
        new_y = rng.randint(0, 9)
        while (new_x, new_y) == (obj_x, obj_y) or (new_x, new_y) == (ax, ay):
            new_x = rng.randint(0, 9)
            new_y = rng.randint(0, 9)
        ball.position = (new_x, new_y, 0)

        # Phase 2: blind period
        for t in range(third, 2 * third):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Phase 3: turn back and see updated position
        # Face toward the new position
        dx = new_x - ax
        dy = new_y - ay
        if abs(dx) >= abs(dy):
            new_facing = Direction.EAST if dx > 0 else Direction.WEST
        else:
            new_facing = Direction.NORTH if dy > 0 else Direction.SOUTH
        state.agents['observer'].facing = new_facing

        for t in range(2 * third, self.seq_length):
            state.tick = t
            obs = fov.observe(state, 'observer')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        obs_sequence = self._pad_obs(obs_tensors)
        belief_target = self._build_belief_target(belief, state, sorted_obj_ids)

        return obs_sequence, belief_target

    def __iter__(self) -> Iterator:
        from agents.perception import FieldOfView

        worker_info = torch.utils.data.get_worker_info()
        seed = self.seed + (worker_info.id if worker_info else 0)
        per_worker = self.n // (worker_info.num_workers if worker_info else 1)

        rng = random.Random(seed)
        fov = FieldOfView()
        generated = 0

        while generated < per_worker:
            roll = rng.random()
            if roll < 0.40:
                # Simple tracking - belief matches reality
                obs_seq, belief_target = self._generate_tracking(
                    rng, fov, self.encoder)
            elif roll < 0.80:
                # False belief / Sally-Anne
                obs_seq, belief_target = self._generate_false_belief(
                    rng, fov, self.encoder)
            else:
                # Re-observation - belief updates after seeing again
                obs_seq, belief_target = self._generate_reobserve(
                    rng, fov, self.encoder)

            yield obs_seq, belief_target
            generated += 1
