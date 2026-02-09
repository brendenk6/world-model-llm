"""Phase 3 training: Language grounding.

Trains template selector and slot filler networks to map
(state, diff) -> natural language.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
from typing import List, Dict, Iterator

from config import (BATCH_SIZE, LEARNING_RATE, STATE_DIM, MAX_OBJECTS,
                    TEMPLATE_HIDDEN_DIM, N_TEMPLATES, N_SLOTS, VOCAB_SIZE)
from learner.encoding import StateEncoder
from training.data_generator import EpisodeGenerator
from language.narrate import Narrator
from language.templates import NARRATION_TEMPLATES


class TemplateSelectorNet(nn.Module):
    """Given state encoding, predict which narration template to use."""

    def __init__(self, input_dim: int = STATE_DIM * 2,
                 n_templates: int = len(NARRATION_TEMPLATES),
                 hidden_dim: int = TEMPLATE_HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_templates),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LanguageDataset(IterableDataset):
    """Generates (state_pair, template_index) pairs for template selection training."""

    def __init__(self, n_samples: int, seed: int = 42):
        super().__init__()
        self.n = n_samples
        self.seed = seed
        self.encoder = StateEncoder()
        self.narrator = Narrator()

    def __iter__(self) -> Iterator:
        generator = EpisodeGenerator(self.seed)
        generated = 0
        episode = []

        while generated < self.n:
            if not episode:
                episode = generator.generate_episode(max_steps=30)

            if not episode:
                continue

            transition = episode.pop(0)
            narration = self.narrator.narrate_transition(transition)

            if not narration.strip():
                continue

            # Encode state pair (before + after)
            state_before = self.encoder.encode_state(transition.state_before)
            state_after = self.encoder.encode_state(transition.state_after)
            state_pair = torch.cat([state_before, state_after])

            # Determine which template was used (by matching pattern)
            template_idx = self._match_template(narration)

            yield state_pair, torch.tensor(template_idx, dtype=torch.long)
            generated += 1

    def _match_template(self, narration: str) -> int:
        """Match generated narration to the closest template index."""
        narration_lower = narration.lower()

        # Simple heuristic matching
        if "walked" in narration_lower or "went" in narration_lower:
            return 2  # move template
        elif "picked up" in narration_lower or "grabbed" in narration_lower:
            return 0  # simple_action
        elif "put down" in narration_lower or "placed" in narration_lower:
            if "in " in narration_lower:
                return 1  # action_with_location
            return 0
        elif "pushed" in narration_lower:
            return 5  # push
        elif "fell" in narration_lower:
            if "floor" in narration_lower:
                return 4  # fall_floor
            return 3  # fall
        elif "looked" in narration_lower:
            return 6  # look
        elif "waited" in narration_lower:
            return 7  # wait
        return 0  # default


def train_phase3(n_samples: int = 5000, epochs: int = 20,
                 batch_size: int = BATCH_SIZE, lr: float = LEARNING_RATE,
                 checkpoint_dir: str = "checkpoints",
                 verbose: bool = True) -> TemplateSelectorNet:
    """Train the template selector."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    n_templates = len(NARRATION_TEMPLATES)
    model = TemplateSelectorNet(n_templates=n_templates)

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"TemplateSelectorNet: {n_params:,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        dataset = LanguageDataset(n_samples=n_samples, seed=42 + epoch)
        dataloader = DataLoader(dataset, batch_size=batch_size)

        epoch_loss = 0.0
        n_batches = 0
        correct = 0
        total = 0
        t0 = time.time()

        for state_pair, template_idx in dataloader:
            logits = model(state_pair)
            loss = loss_fn(logits, template_idx)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            correct += (logits.argmax(1) == template_idx).sum().item()
            total += template_idx.shape[0]

        avg_loss = epoch_loss / max(1, n_batches)
        accuracy = correct / max(1, total)
        elapsed = time.time() - t0

        if verbose:
            print(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} "
                  f"acc={accuracy:.3f} ({elapsed:.1f}s)")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(),
                        os.path.join(checkpoint_dir, "template_selector.pt"))

    if verbose:
        print(f"Best loss: {best_loss:.4f}")

    return model


def validate_phase3(verbose: bool = True) -> dict:
    """Validate language generation quality."""
    narrator = Narrator()
    generator = EpisodeGenerator(seed=7777)

    n_episodes = 5
    results = {
        "grammatical": 0,
        "has_content": 0,
        "total_sentences": 0,
    }

    for _ in range(n_episodes):
        episode = generator.generate_episode(max_steps=20)
        narration = narrator.narrate_episode(episode)

        sentences = [s.strip() for s in narration.split('.') if s.strip()]
        results["total_sentences"] += len(sentences)

        for s in sentences:
            s = s.strip()
            if s:
                results["has_content"] += 1
                # Basic grammar check: starts with capital, has words
                if s[0].isupper() and len(s.split()) >= 2:
                    results["grammatical"] += 1

    total = max(1, results["total_sentences"])
    results["grammatical_rate"] = results["grammatical"] / total
    results["content_rate"] = results["has_content"] / total

    if verbose:
        print(f"Total sentences: {results['total_sentences']}")
        print(f"Grammatical: {results['grammatical_rate']*100:.1f}%")
        print(f"Has content: {results['content_rate']*100:.1f}%")

        # Show sample narration
        episode = generator.generate_episode(max_steps=10)
        print("\n--- Sample Narration ---")
        print(narrator.narrate_episode(episode))

    return results


if __name__ == "__main__":
    model = train_phase3(n_samples=2000, epochs=10)
    validate_phase3()
