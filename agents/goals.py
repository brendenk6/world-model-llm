"""Goal representation and simple planning for agents."""

from dataclasses import dataclass, field
from typing import List, Optional, Callable
from enum import Enum, auto

from world.types import Position, ActionType
from world.simulator import WorldState


class GoalType(Enum):
    MOVE_TO = auto()        # agent wants to be at position
    GET_OBJECT = auto()     # agent wants to hold object
    PLACE_OBJECT = auto()   # agent wants object at position
    CONTAIN_OBJECT = auto() # agent wants object in container


@dataclass
class Goal:
    goal_type: GoalType
    target_id: Optional[str] = None    # object or agent id
    target_position: Optional[Position] = None
    container_id: Optional[str] = None
    priority: float = 1.0
    completed: bool = False

    def is_satisfied(self, state: WorldState, agent_id: str) -> bool:
        """Check if this goal is satisfied in the current state."""
        if self.goal_type == GoalType.MOVE_TO:
            agent = state.agents.get(agent_id)
            return agent is not None and agent.position == self.target_position

        elif self.goal_type == GoalType.GET_OBJECT:
            agent = state.agents.get(agent_id)
            return agent is not None and agent.holding == self.target_id

        elif self.goal_type == GoalType.PLACE_OBJECT:
            obj = state.objects.get(self.target_id)
            return (obj is not None and obj.position == self.target_position
                    and obj.held_by is None)

        elif self.goal_type == GoalType.CONTAIN_OBJECT:
            obj = state.objects.get(self.target_id)
            return obj is not None and obj.contained_in == self.container_id

        return False


@dataclass
class GoalStack:
    """Stack of goals for an agent, ordered by priority."""
    goals: List[Goal] = field(default_factory=list)

    def push(self, goal: Goal):
        self.goals.append(goal)
        self.goals.sort(key=lambda g: -g.priority)

    def pop(self) -> Optional[Goal]:
        if self.goals:
            return self.goals.pop(0)
        return None

    def peek(self) -> Optional[Goal]:
        return self.goals[0] if self.goals else None

    def update(self, state: WorldState, agent_id: str):
        """Remove completed goals."""
        self.goals = [g for g in self.goals
                      if not g.is_satisfied(state, agent_id)]

    @property
    def empty(self) -> bool:
        return len(self.goals) == 0
