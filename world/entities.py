"""Entity dataclasses: Objects and Agents that populate the world."""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import uuid
import copy

from world.types import Position, Material, ObjectType, Direction


@dataclass
class ObjectProperties:
    weight: float          # 0.1 (ball) to 50.0 (table)
    size: Tuple[int, int, int]  # bounding box in grid cells
    color: str
    material: Material
    is_container: bool     # can hold other objects inside
    is_surface: bool       # can support objects on top
    is_movable: bool       # can be picked up / pushed
    container_capacity: int = 0  # how many objects fit inside


@dataclass
class WorldObject:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    position: Position = (0, 0, 0)
    name: str = ""
    object_type: ObjectType = ObjectType.BALL
    properties: Optional[ObjectProperties] = None
    held_by: Optional[str] = None        # agent_id if held
    contained_in: Optional[str] = None   # object_id if inside container
    resting_on: Optional[str] = None     # object_id if on a surface
    contents: List[str] = field(default_factory=list)  # ids of contained objects

    def copy(self) -> 'WorldObject':
        new = copy.copy(self)
        new.contents = list(self.contents)
        if self.properties:
            new.properties = copy.copy(self.properties)
        return new


@dataclass
class Agent:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    position: Position = (0, 0, 0)
    name: str = ""
    facing: Direction = Direction.NORTH
    holding: Optional[str] = None   # object_id if holding something
    reach: int = 1                  # how far agent can interact

    def copy(self) -> 'Agent':
        return copy.copy(self)


# --- Factory functions for common object presets ---

def make_ball(color: str = "red", position: Position = (0, 0, 0),
              name: str = "") -> WorldObject:
    obj = WorldObject(
        position=position,
        name=name or f"{color} ball",
        object_type=ObjectType.BALL,
        properties=ObjectProperties(
            weight=0.5, size=(1, 1, 1), color=color,
            material=Material.RUBBER, is_container=False,
            is_surface=False, is_movable=True,
        ),
    )
    return obj


def make_table(color: str = "brown", position: Position = (0, 0, 0),
               name: str = "") -> WorldObject:
    obj = WorldObject(
        position=position,
        name=name or f"{color} table",
        object_type=ObjectType.TABLE,
        properties=ObjectProperties(
            weight=20.0, size=(3, 3, 1), color=color,
            material=Material.WOOD, is_container=False,
            is_surface=True, is_movable=False,
        ),
    )
    return obj


def make_cup(color: str = "white", position: Position = (0, 0, 0),
             name: str = "") -> WorldObject:
    obj = WorldObject(
        position=position,
        name=name or f"{color} cup",
        object_type=ObjectType.CUP,
        properties=ObjectProperties(
            weight=0.3, size=(1, 1, 1), color=color,
            material=Material.GLASS, is_container=True,
            is_surface=False, is_movable=True,
            container_capacity=1,
        ),
    )
    return obj


def make_box(color: str = "brown", position: Position = (0, 0, 0),
             name: str = "") -> WorldObject:
    obj = WorldObject(
        position=position,
        name=name or f"{color} box",
        object_type=ObjectType.BOX,
        properties=ObjectProperties(
            weight=1.0, size=(2, 2, 2), color=color,
            material=Material.WOOD, is_container=True,
            is_surface=False, is_movable=True,
            container_capacity=3,
        ),
    )
    return obj


def make_shelf(color: str = "brown", position: Position = (0, 0, 0),
               name: str = "") -> WorldObject:
    obj = WorldObject(
        position=position,
        name=name or f"{color} shelf",
        object_type=ObjectType.SHELF,
        properties=ObjectProperties(
            weight=30.0, size=(4, 1, 3), color=color,
            material=Material.WOOD, is_container=False,
            is_surface=True, is_movable=False,
        ),
    )
    return obj
