import math
from enum import Enum

# Heading convention matches MyAlgorithm/algorithm.py:
# headings are non-negative angles in degrees measured anti-clockwise from EAST.
class Orientation(int, Enum):
    RIGHT = 0
    UP = 90
    LEFT = 180
    DOWN = 270

    def __int__(self):
        return self.value

# =========================
# Global config (kept in sync with MyAlgorithm/algorithm.py)
# =========================
GRID_MIN = 0.0
GRID_MAX = 20.0
GRID_WIDTH = int(GRID_MAX - GRID_MIN)
GRID_HEIGHT = int(GRID_MAX - GRID_MIN)

STEP = 0.5  # movement / sampling resolution in grid units
VIEW_ANGLE_DEG = 30
IMAGE_ANGLE_DEG = VIEW_ANGLE_DEG
TURN_STEP_DEG = 90
TURN_STEP_RAD = math.radians(TURN_STEP_DEG)
FULL_TURN_DEG = 360
STEP_COST_STRAIGHT = STEP
VIEW_K_MIN = 2.5
VIEW_K_MAX = 5.25
VIEW_OBSTRUCTION_INFLATION = 0.5
OPTIMAL_VIEW = 5
CENTER_VIEWS = tuple(x / 2 for x in range(5, 21))
OFF_CENTER_VIEWS = tuple(x / 2 for x in range(8, 21))
OFF_CENTER_SHIFTS = (0.25, 0.5)

ROBOT_HALF_DIAGONAL = 1.6
OBSTACLE_HALF_WIDTH = 0.5

# Robot kinematics reference point:
# The planner Node represents the midpoint of the rear axle (not geometric centre).
# For a 2x2 robot, centre is 1.0 from the rear side; rear axle is 0.25 from rear side,
# so rear-axle -> centre offset is 0.75 along the heading direction.
REAR_AXLE_TO_CENTER = 0.75
ROBOT_CAMERA_OFFSET = REAR_AXLE_TO_CENTER
OBSTACLE_FACE_OFFSET = OBSTACLE_HALF_WIDTH

# =========================
# Analytic turn kinematics for a 30° sweep of an axis-aligned ellipse
# =========================
# Each tuple is (ellipse radius along heading axis, ellipse radius along orthogonal axis).
TURN_DELTAS = {
    "FR": (3.25, 3.25),
    "FL": (2.5, 2.5),
    "BR": (3.25, 3.25),
    "BL": (2.5, 2.5),
}

# Default per-action edge cost for turns.
# Cost is the Manhattan change in the local endpoint displacement for the 30° turn step.
TURN_COSTS = {
    act: a_axis * math.sin(TURN_STEP_RAD) + b_axis * (1.0 - math.cos(TURN_STEP_RAD))
    for act, (a_axis, b_axis) in TURN_DELTAS.items()
}
