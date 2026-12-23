import numpy as np

REPO_ID = "Gabrijel/what-happens-next-physics-101"
REVISION = "ef56cf92c96a437e2c69e23893961dacdafc0627"

SPLIT = "validation"
NUM_EXAMPLES = 1456
SCENARIOS = ("fall", "liquid", "multi", "ramp", "spring")
VIEWS = ("camera", "kinect")

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 464
NUM_FRAMES = 30

GRID_HEIGHT = 64
GRID_WIDTH = 116
GRID_STEP = 4.0
GRID_OFFSET = 2.5
EVAL_STRIDE = 2
EVAL_GRID_SHAPE = (GRID_HEIGHT // EVAL_STRIDE, GRID_WIDTH // EVAL_STRIDE)
NUM_EVAL_POINTS = EVAL_GRID_SHAPE[0] * EVAL_GRID_SHAPE[1]

PAPER_FRAMES = 25


def grid_queries(stride=EVAL_STRIDE):
    ys = GRID_OFFSET + GRID_STEP * np.arange(GRID_HEIGHT, dtype=np.float32)[::stride]
    xs = GRID_OFFSET + GRID_STEP * np.arange(GRID_WIDTH, dtype=np.float32)[::stride]
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)


def grid_index(stride=EVAL_STRIDE):
    index = np.arange(GRID_HEIGHT * GRID_WIDTH).reshape(GRID_HEIGHT, GRID_WIDTH)
    return index[::stride, ::stride].reshape(-1)
