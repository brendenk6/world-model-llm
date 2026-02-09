"""Physics engine: gravity, collision, support, and containment on a discrete grid."""

from typing import Optional, Tuple, TYPE_CHECKING

from config import GRID_SIZE, MAX_PHYSICS_ITERATIONS
from world.types import Position

if TYPE_CHECKING:
    from world.simulator import WorldState


def _in_bounds(pos: Position, grid_size: Tuple[int, int, int] = GRID_SIZE) -> bool:
    return all(0 <= p < g for p, g in zip(pos, grid_size))


def _cells_occupied(pos: Position, size: Tuple[int, int, int]) -> list:
    """Return all grid cells occupied by an object at pos with given size."""
    cells = []
    for dx in range(size[0]):
        for dy in range(size[1]):
            for dz in range(size[2]):
                cells.append((pos[0] + dx, pos[1] + dy, pos[2] + dz))
    return cells


def _manhattan_distance(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


class PhysicsEngine:
    def __init__(self, grid_size: Tuple[int, int, int] = GRID_SIZE):
        self.grid_size = grid_size

    def _build_occupancy(self, state: 'WorldState', exclude_id: Optional[str] = None) -> set:
        """Build a set of all occupied cells, optionally excluding one entity."""
        occupied = set()
        for oid, obj in state.objects.items():
            if oid == exclude_id:
                continue
            if obj.held_by is not None:
                continue  # held objects don't occupy grid cells
            if obj.contained_in is not None:
                continue  # contained objects don't occupy grid cells
            size = obj.properties.size if obj.properties else (1, 1, 1)
            for cell in _cells_occupied(obj.position, size):
                occupied.add(cell)
        for aid, agent in state.agents.items():
            if aid == exclude_id:
                continue
            occupied.add(agent.position)
        return occupied

    def check_collision(self, state: 'WorldState', entity_id: str,
                        new_pos: Position, size: Tuple[int, int, int] = (1, 1, 1)) -> bool:
        """Check if entity can move to new_pos without overlapping. Returns True if blocked."""
        new_cells = _cells_occupied(new_pos, size)
        # Check bounds
        for cell in new_cells:
            if not _in_bounds(cell, self.grid_size):
                return True
        # Check other entities
        occupied = self._build_occupancy(state, exclude_id=entity_id)
        for cell in new_cells:
            if cell in occupied:
                return True
        return False

    def find_support(self, state: 'WorldState', obj_id: str) -> Optional[str]:
        """What is this object resting on? Returns supporter id or None.

        An object is supported if there is a surface object directly below it.
        """
        obj = state.objects[obj_id]
        if obj.held_by is not None or obj.contained_in is not None:
            return None

        size = obj.properties.size if obj.properties else (1, 1, 1)
        # Check cells directly below the object
        below_cells = set()
        for dx in range(size[0]):
            for dy in range(size[1]):
                below_cells.add((obj.position[0] + dx, obj.position[1] + dy,
                                 obj.position[2] - 1))

        for other_id, other in state.objects.items():
            if other_id == obj_id:
                continue
            if other.held_by is not None or other.contained_in is not None:
                continue
            if not other.properties or not other.properties.is_surface:
                continue
            other_size = other.properties.size
            other_cells = set(_cells_occupied(other.position, other_size))
            # The top surface of the other object
            top_z = other.position[2] + other_size[2] - 1
            top_cells = {(x, y, z) for x, y, z in other_cells if z == top_z}
            # Check if any below_cell is one above a top cell
            for bc in below_cells:
                if (bc[0], bc[1], bc[2]) in top_cells:
                    return other_id

        return None

    def check_containment(self, state: 'WorldState', obj_id: str,
                          container_id: str) -> bool:
        """Can obj fit inside container? Checks capacity and size."""
        container = state.objects[container_id]
        obj = state.objects[obj_id]
        if not container.properties or not container.properties.is_container:
            return False
        if len(container.contents) >= container.properties.container_capacity:
            return False
        # Object must be smaller than container
        obj_size = obj.properties.size if obj.properties else (1, 1, 1)
        cont_size = container.properties.size
        if any(o >= c for o, c in zip(obj_size, cont_size)):
            return False
        return True

    def apply_gravity(self, state: 'WorldState') -> list:
        """All unsupported objects fall until supported or on floor.
        Returns list of (obj_id, old_pos, new_pos) for objects that fell."""
        falls = []
        for obj_id, obj in state.objects.items():
            if obj.held_by is not None or obj.contained_in is not None:
                continue
            if obj.position[2] == 0:
                continue  # already on floor

            # Check if supported
            if obj.resting_on is not None:
                # Verify the support is still valid
                supporter = state.objects.get(obj.resting_on)
                if supporter is not None and supporter.held_by is None and supporter.contained_in is None:
                    sup_size = supporter.properties.size if supporter.properties else (1, 1, 1)
                    sup_top_z = supporter.position[2] + sup_size[2]
                    if obj.position[2] == sup_top_z:
                        # Check horizontal overlap
                        obj_size = obj.properties.size if obj.properties else (1, 1, 1)
                        overlap = self._has_horizontal_overlap(
                            obj.position, obj_size, supporter.position, sup_size)
                        if overlap:
                            continue  # still supported

            # Not supported - fall one cell
            old_pos = obj.position
            new_z = max(0, obj.position[2] - 1)
            new_pos = (obj.position[0], obj.position[1], new_z)

            # Check for collision while falling
            size = obj.properties.size if obj.properties else (1, 1, 1)
            if not self.check_collision(state, obj_id, new_pos, size):
                obj.position = new_pos
                obj.resting_on = None
                if old_pos != new_pos:
                    falls.append((obj_id, old_pos, new_pos))

        return falls

    def _has_horizontal_overlap(self, pos1: Position, size1: Tuple[int, int, int],
                                 pos2: Position, size2: Tuple[int, int, int]) -> bool:
        """Check if two objects overlap in x-y plane."""
        x_overlap = (pos1[0] < pos2[0] + size2[0]) and (pos2[0] < pos1[0] + size1[0])
        y_overlap = (pos1[1] < pos2[1] + size2[1]) and (pos2[1] < pos1[1] + size1[1])
        return x_overlap and y_overlap

    def update_support_relations(self, state: 'WorldState') -> list:
        """Update resting_on for all objects. Returns changes."""
        changes = []
        for obj_id, obj in state.objects.items():
            if obj.held_by is not None or obj.contained_in is not None:
                old_support = obj.resting_on
                if old_support is not None:
                    obj.resting_on = None
                    changes.append((obj_id, old_support, None))
                continue

            old_support = obj.resting_on
            new_support = self.find_support(state, obj_id)

            # Also count floor as implicit support (z==0)
            if obj.position[2] == 0:
                new_support = new_support  # floor is implicit, not tracked

            if old_support != new_support:
                obj.resting_on = new_support
                changes.append((obj_id, old_support, new_support))

        return changes

    def resolve_physics(self, state: 'WorldState') -> Tuple[list, list]:
        """Apply all physics rules until stable state reached.
        Returns (all_falls, all_support_changes)."""
        all_falls = []
        all_support_changes = []

        for _ in range(MAX_PHYSICS_ITERATIONS):
            support_changes = self.update_support_relations(state)
            all_support_changes.extend(support_changes)

            falls = self.apply_gravity(state)
            all_falls.extend(falls)

            if not falls and not support_changes:
                break  # stable

        return all_falls, all_support_changes
