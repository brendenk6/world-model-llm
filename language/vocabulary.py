"""Domain vocabulary and word mappings for language generation."""

from world.types import ObjectType, Material, ActionType, Direction


OBJECT_NAMES = {
    ObjectType.BALL: ["ball", "sphere"],
    ObjectType.TABLE: ["table"],
    ObjectType.CUP: ["cup", "mug"],
    ObjectType.BOX: ["box", "container"],
    ObjectType.SHELF: ["shelf"],
}

MATERIAL_ADJECTIVES = {
    Material.WOOD: "wooden",
    Material.METAL: "metal",
    Material.RUBBER: "rubber",
    Material.GLASS: "glass",
}

ACTION_VERBS = {
    ActionType.MOVE: ["walked", "moved", "went"],
    ActionType.PICK_UP: ["picked up", "grabbed", "took"],
    ActionType.PUT_DOWN: ["put down", "placed", "set down"],
    ActionType.PUSH: ["pushed", "shoved", "nudged"],
    ActionType.LOOK: ["looked", "glanced", "observed"],
    ActionType.WAIT: ["waited", "stood still", "did nothing"],
}

DIRECTION_WORDS = {
    Direction.NORTH: "north",
    Direction.SOUTH: "south",
    Direction.EAST: "east",
    Direction.WEST: "west",
    Direction.UP: "up",
    Direction.DOWN: "down",
}

DIRECTION_PREPOSITIONS = {
    Direction.NORTH: "to the north",
    Direction.SOUTH: "to the south",
    Direction.EAST: "to the east",
    Direction.WEST: "to the west",
    Direction.UP: "upward",
    Direction.DOWN: "downward",
}


def object_name(obj) -> str:
    """Get a natural name for an object, e.g. 'the red ball'."""
    if obj.name:
        return f"the {obj.name}"
    color = obj.properties.color if obj.properties else ""
    type_name = OBJECT_NAMES.get(obj.object_type, [str(obj.object_type)])[0]
    if color:
        return f"the {color} {type_name}"
    return f"the {type_name}"


def agent_name(agent) -> str:
    """Get a natural name for an agent."""
    return agent.name if agent.name else agent.id


def article(name: str) -> str:
    """Add article: 'a' or 'an'."""
    if name.startswith(("the ", "The ")):
        return name
    vowels = "aeiouAEIOU"
    art = "an" if name[0] in vowels else "a"
    return f"{art} {name}"


def manhattan_distance(a, b) -> int:
    return sum(abs(x - y) for x, y in zip(a, b))
