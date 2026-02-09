"""Shared enums, constants, and type aliases for the world simulation."""

from enum import Enum, auto
from typing import Tuple

Position = Tuple[int, int, int]  # (x, y, z)


class Material(Enum):
    WOOD = auto()
    METAL = auto()
    RUBBER = auto()
    GLASS = auto()


class ActionType(Enum):
    MOVE = auto()       # agent moves to adjacent cell
    PICK_UP = auto()    # agent picks up object within reach
    PUT_DOWN = auto()   # agent places held object
    PUSH = auto()       # agent pushes object in a direction
    LOOK = auto()       # agent observes (updates perception)
    WAIT = auto()       # no-op, time passes


class ObjectType(Enum):
    BALL = auto()
    TABLE = auto()
    CUP = auto()
    BOX = auto()
    SHELF = auto()


class Direction(Enum):
    NORTH = (0, 1, 0)
    SOUTH = (0, -1, 0)
    EAST = (1, 0, 0)
    WEST = (-1, 0, 0)
    UP = (0, 0, 1)
    DOWN = (0, 0, -1)
