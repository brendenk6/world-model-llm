"""Field of view and partial observability for agents."""

from dataclasses import dataclass, field
from typing import Dict, Set
import math

from config import VIEW_RANGE, VIEW_ANGLE, GRID_SIZE
from world.types import Position, Direction
from world.entities import WorldObject, Agent
from world.simulator import WorldState


@dataclass
class Observation:
    """What an agent can currently perceive."""
    visible_objects: Dict[str, WorldObject]
    visible_agents: Dict[str, Agent]
    agent_position: Position
    agent_facing: Direction
    tick: int


class FieldOfView:
    def __init__(self, view_range: int = VIEW_RANGE, view_angle: int = VIEW_ANGLE):
        self.view_range = view_range
        self.view_angle = view_angle

    def visible_cells(self, agent: Agent) -> Set[Position]:
        """Compute which cells the agent can see from current position+facing.
        Uses a cone-shaped FOV in the direction the agent is facing."""
        visible = set()
        ax, ay, az = agent.position

        # Direction vector from facing
        dx, dy, dz = agent.facing.value
        # For UP/DOWN facing, we use the horizontal plane
        if dx == 0 and dy == 0:
            # Looking up or down - see a cylinder around the agent
            for x in range(max(0, ax - self.view_range), min(GRID_SIZE[0], ax + self.view_range + 1)):
                for y in range(max(0, ay - self.view_range), min(GRID_SIZE[1], ay + self.view_range + 1)):
                    for z in range(max(0, az - self.view_range), min(GRID_SIZE[2], az + self.view_range + 1)):
                        dist = math.sqrt((x - ax)**2 + (y - ay)**2 + (z - az)**2)
                        if dist <= self.view_range:
                            visible.add((x, y, z))
            return visible

        # Horizontal facing: compute cone
        half_angle = self.view_angle / 2.0
        facing_angle = math.atan2(dy, dx)

        for x in range(max(0, ax - self.view_range), min(GRID_SIZE[0], ax + self.view_range + 1)):
            for y in range(max(0, ay - self.view_range), min(GRID_SIZE[1], ay + self.view_range + 1)):
                for z in range(max(0, az - self.view_range), min(GRID_SIZE[2], az + self.view_range + 1)):
                    # Distance check
                    dist = math.sqrt((x - ax)**2 + (y - ay)**2 + (z - az)**2)
                    if dist > self.view_range or dist == 0:
                        if dist == 0:
                            visible.add((x, y, z))
                        continue

                    # Angle check in x-y plane
                    cell_angle = math.atan2(y - ay, x - ax)
                    angle_diff = abs(math.degrees(cell_angle - facing_angle))
                    # Normalize to [0, 180]
                    angle_diff = angle_diff % 360
                    if angle_diff > 180:
                        angle_diff = 360 - angle_diff

                    if angle_diff <= half_angle:
                        visible.add((x, y, z))

        return visible

    def observe(self, state: WorldState, agent_id: str) -> Observation:
        """What can this agent currently perceive?"""
        agent = state.agents[agent_id]
        visible = self.visible_cells(agent)

        # Find visible objects
        visible_objects = {}
        for oid, obj in state.objects.items():
            if obj.held_by == agent_id:
                # Agent always knows what it's holding
                visible_objects[oid] = obj
                continue
            if obj.contained_in is not None:
                # Can't see inside containers unless adjacent
                container = state.objects.get(obj.contained_in)
                if container and container.position in visible:
                    dist = math.sqrt(sum((a - b)**2 for a, b in
                                         zip(agent.position, container.position)))
                    if dist <= 1.5:  # adjacent
                        visible_objects[oid] = obj
                continue
            if obj.position in visible:
                visible_objects[oid] = obj

        # Find visible agents
        visible_agents = {}
        for aid, ag in state.agents.items():
            if aid == agent_id:
                continue
            if ag.position in visible:
                visible_agents[aid] = ag

        return Observation(
            visible_objects=visible_objects,
            visible_agents=visible_agents,
            agent_position=agent.position,
            agent_facing=agent.facing,
            tick=state.tick,
        )
