"""Phase 2 training: Learn belief tracking from observation sequences.

Trains MindModelNet to predict what an agent believes about object
positions given their observation history.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, LEARNING_RATE, MIND_MODEL_EPOCHS,
                    EPISODES_PHASE2, MAX_OBJECTS, GRID_SIZE)
from learner.mind_model import MindModelNet
from learner.world_model import count_parameters
from training.data_generator import BeliefDataset


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE loss that ignores entries where target is -1 (unknown)."""
    mask = (target >= 0).float()  # (batch, n_objects, 3)
    if mask.sum() == 0:
        return torch.tensor(0.0)
    diff = (pred - target) ** 2 * mask
    return diff.sum() / mask.sum()


def train_phase2(n_sequences: int = None, epochs: int = MIND_MODEL_EPOCHS,
                 batch_size: int = BATCH_SIZE, lr: float = LEARNING_RATE,
                 seq_length: int = 20,
                 checkpoint_dir: str = "checkpoints",
                 verbose: bool = True) -> MindModelNet:
    """Train the mind model on observation sequences."""
    if n_sequences is None:
        n_sequences = EPISODES_PHASE2

    os.makedirs(checkpoint_dir, exist_ok=True)

    model = MindModelNet()
    if verbose:
        print(f"MindModelNet: {count_parameters(model):,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        dataset = BeliefDataset(n_sequences=n_sequences,
                                seq_length=seq_length,
                                seed=42 + epoch)
        dataloader = DataLoader(dataset, batch_size=batch_size)

        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for obs_seq, belief_target in dataloader:
            pred_beliefs = model(obs_seq)
            loss = masked_mse_loss(pred_beliefs, belief_target)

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
            model.save(os.path.join(checkpoint_dir, "mind_model.pt"))

    if verbose:
        print(f"Best loss: {best_loss:.6f}")

    return model


def validate_sally_anne(model: MindModelNet, verbose: bool = True) -> dict:
    """Run Sally-Anne false belief test on the trained model."""
    from world.entities import make_ball, Agent
    from world.types import Direction
    from world.simulator import WorldState
    from agents.perception import FieldOfView
    from agents.mind import BeliefState
    from learner.encoding import StateEncoder

    encoder = StateEncoder()
    fov = FieldOfView()

    n_trials = 20
    correct = 0

    for trial in range(n_trials):
        # Setup: ball visible, then moved while agent looks away
        state = WorldState()
        ball = make_ball('red', (5, 5, 0))
        state.add_object(ball)
        agent = Agent(id='bob', position=(6, 5, 0), name='Bob',
                      facing=Direction.WEST)
        state.add_agent(agent)

        belief = BeliefState('bob')
        obs_tensors = []

        # Bob sees ball at (5,5,0) for 5 steps
        for t in range(5):
            state.tick = t
            obs = fov.observe(state, 'bob')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Bob turns away
        state.agents['bob'].facing = Direction.EAST
        ball.position = (3, 3, 0)  # ball moves

        # Bob observes for 5 more steps (doesn't see ball)
        for t in range(5, 10):
            state.tick = t
            obs = fov.observe(state, 'bob')
            belief.update(obs)
            obs_tensors.append(encoder.encode_observation(obs))

        # Pad to 20
        while len(obs_tensors) < 20:
            obs_tensors.append(torch.zeros_like(obs_tensors[0]))

        obs_seq = torch.stack(obs_tensors).unsqueeze(0)  # (1, 20, 768)

        with torch.no_grad():
            pred = model(obs_seq)  # (1, MAX_OBJECTS, 3)

        # Check if predicted belief matches stale position (5,5,0) not actual (3,3,0)
        sorted_obj_ids = sorted(state.objects.keys())[:MAX_OBJECTS]
        if ball.id in sorted_obj_ids:
            ball_idx = sorted_obj_ids.index(ball.id)
            pred_pos = pred[0, ball_idx].numpy()
            pred_x = pred_pos[0] * (GRID_SIZE[0] - 1)
            pred_y = pred_pos[1] * (GRID_SIZE[1] - 1)
            pred_z = pred_pos[2] * (GRID_SIZE[2] - 1)

            # Ground truth belief is (5,5,0) - stale
            stale_err = abs(pred_x - 5) + abs(pred_y - 5) + abs(pred_z - 0)
            actual_err = abs(pred_x - 3) + abs(pred_y - 3) + abs(pred_z - 0)

            if stale_err < actual_err:
                correct += 1

    accuracy = correct / n_trials
    results = {"sally_anne_accuracy": accuracy}

    if verbose:
        print(f"Sally-Anne test: {correct}/{n_trials} = {accuracy*100:.1f}%")
        print(f"Target: >80%")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 2: Train mind model")
    parser.add_argument("--sequences", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=MIND_MODEL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    model = train_phase2(
        n_sequences=args.sequences,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    validate_sally_anne(model)
