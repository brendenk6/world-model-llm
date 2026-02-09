"""Phase 1 training: Learn physics from state transitions.

Trains WorldModelNet to predict next state given current state + action.
Target: loss < 0.001.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, LEARNING_RATE, WORLD_MODEL_EPOCHS,
                    EPISODES_PHASE1, MAX_EPISODE_LENGTH)
from learner.world_model import WorldModelNet, count_parameters
from training.data_generator import TransitionDataset


def train_phase1(n_transitions: int = None, epochs: int = WORLD_MODEL_EPOCHS,
                 batch_size: int = BATCH_SIZE, lr: float = LEARNING_RATE,
                 checkpoint_dir: str = "checkpoints",
                 verbose: bool = True) -> WorldModelNet:
    """Train the world model on physics transitions."""
    if n_transitions is None:
        n_transitions = EPISODES_PHASE1 * MAX_EPISODE_LENGTH

    os.makedirs(checkpoint_dir, exist_ok=True)

    model = WorldModelNet()
    if verbose:
        print(f"WorldModelNet: {count_parameters(model):,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        dataset = TransitionDataset(n_transitions=n_transitions,
                                     seed=42 + epoch)
        dataloader = DataLoader(dataset, batch_size=batch_size)

        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for state, action, next_state in dataloader:
            pred_next = model(state, action)
            loss = loss_fn(pred_next, next_state)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)
        elapsed = time.time() - t0

        if verbose:
            print(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.6f} "
                  f"({elapsed:.1f}s, {n_batches} batches)")

        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save(os.path.join(checkpoint_dir, "world_model.pt"))

        # Early stopping
        if avg_loss < 0.001:
            if verbose:
                print(f"Target loss reached at epoch {epoch+1}!")
            break

    if verbose:
        print(f"Best loss: {best_loss:.6f}")

    return model


def validate_phase1(model: WorldModelNet, n_transitions: int = 1000,
                    verbose: bool = True) -> dict:
    """Validate the trained world model."""
    from learner.encoding import StateEncoder
    from training.data_generator import EpisodeGenerator

    model.eval()
    encoder = StateEncoder()
    generator = EpisodeGenerator(seed=9999)

    loss_fn = nn.MSELoss()
    total_loss = 0.0
    n_samples = 0

    # Single-step accuracy
    episode = generator.generate_episode(max_steps=min(n_transitions, 100))
    for t in episode:
        state_t = encoder.encode_state(t.state_before).unsqueeze(0)
        action_t = encoder.encode_actions(t.actions, t.state_before).unsqueeze(0)
        next_t = encoder.encode_state(t.state_after).unsqueeze(0)

        with torch.no_grad():
            pred = model(state_t, action_t)
            loss = loss_fn(pred, next_t)
            total_loss += loss.item()
            n_samples += 1

    avg_loss = total_loss / max(1, n_samples)

    # Multi-step rollout accuracy
    episode2 = generator.generate_episode(max_steps=5)
    if len(episode2) >= 5:
        initial = encoder.encode_state(episode2[0].state_before)
        actions = torch.stack([
            encoder.encode_actions(t.actions, t.state_before)
            for t in episode2[:5]
        ])
        predicted_states = model.predict_trajectory(initial, actions)
        final_actual = encoder.encode_state(episode2[4].state_after)
        rollout_error = torch.mean((predicted_states[-1] - final_actual) ** 2).item()
    else:
        rollout_error = -1

    results = {
        "single_step_loss": avg_loss,
        "5_step_rollout_mse": rollout_error,
    }

    if verbose:
        print(f"Validation - Single-step loss: {avg_loss:.6f}")
        print(f"Validation - 5-step rollout MSE: {rollout_error:.6f}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 1: Train world model")
    parser.add_argument("--transitions", type=int, default=50000,
                        help="Number of transitions to train on")
    parser.add_argument("--epochs", type=int, default=WORLD_MODEL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    model = train_phase1(
        n_transitions=args.transitions,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    validate_phase1(model)
