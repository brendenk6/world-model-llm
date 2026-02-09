"""Episodic and working memory for agents."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Set

from world.types import Position
from agents.perception import Observation


@dataclass
class WorkingMemory:
    """What the agent currently 'knows' / believes about the world."""
    believed_positions: Dict[str, Position] = field(default_factory=dict)
    believed_holders: Dict[str, Optional[str]] = field(default_factory=dict)
    known_objects: Set[str] = field(default_factory=set)
    last_updated: Dict[str, int] = field(default_factory=dict)


@dataclass
class EpisodicMemory:
    """Stores a sequence of observations -- the agent's personal history."""
    observations: list = field(default_factory=list)
    max_length: int = 200

    def add(self, obs: Observation):
        self.observations.append(obs)
        if len(self.observations) > self.max_length:
            self.observations.pop(0)

    def last_seen(self, object_id: str) -> Optional[Observation]:
        """When and where did the agent last see this object?"""
        for obs in reversed(self.observations):
            if object_id in obs.visible_objects:
                return obs
        return None

    def __len__(self):
        return len(self.observations)
