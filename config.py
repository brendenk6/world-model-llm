"""Global configuration constants for the world-model-llm project."""

# Grid
GRID_SIZE = (10, 10, 10)  # x, y, z where z=0 is floor
MAX_OBJECTS = 20
MAX_AGENTS = 2

# Physics
GRAVITY_AXIS = 'z'  # objects fall in -z direction
TICK_RATE = 1  # discrete time steps
MAX_PHYSICS_ITERATIONS = 10  # prevent infinite loops in physics resolution

# Agent perception
VIEW_RANGE = 7  # how far agent can see
VIEW_ANGLE = 120  # degrees, field of view cone

# Neural net encoding
STATE_DIM = 768  # padded state encoding dimension
ACTION_DIM = 16  # padded action encoding dimension
OBJECT_ENCODING_DIM = 32  # floats per object
AGENT_ENCODING_DIM = 10  # floats per agent

# World model (Phase 1)
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
WORLD_MODEL_EPOCHS = 50

# Mind model (Phase 2)
MIND_EMBED_DIM = 64
MIND_HIDDEN_DIM = 64
MIND_MODEL_EPOCHS = 30

# Language model (Phase 3)
N_TEMPLATES = 20
N_SLOTS = 8
VOCAB_SIZE = 100
TEMPLATE_HIDDEN_DIM = 64

# Training data
EPISODES_PHASE1 = 50_000
EPISODES_PHASE2 = 20_000
MAX_EPISODE_LENGTH = 50

# Colors available for objects
COLORS = ["red", "blue", "green", "yellow", "brown", "white", "black", "orange"]
