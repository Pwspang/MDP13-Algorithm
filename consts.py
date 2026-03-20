from enum import Enum

# Heading convention matches MyAlgorithm/algorithm.py:
# 0 = EAST, 1 = NORTH, 2 = WEST, 3 = SOUTH
class Orientation(int, Enum):
    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3

    def __int__(self):
        return self.value

# =========================
# Global config (kept in sync with MyAlgorithm/algorithm.py)
# =========================
GRID_MIN = 0.0
GRID_MAX = 20.0
GRID_WIDTH = int(GRID_MAX - GRID_MIN)
GRID_HEIGHT = int(GRID_MAX - GRID_MIN)

STEP = 0.50  # movement / sampling resolution in grid units
LEFT_TURN_RADIUS = 2.5
RIGHT_TURN_RADIUS = 3.5
STEP_COST_STRAIGHT = STEP
STEP_COST_LEFT_TURN = 2 * LEFT_TURN_RADIUS
STEP_COST_RIGHT_TURN = 2 * RIGHT_TURN_RADIUS
OPTIMAL_VIEW = 3.5
CENTER_VIEWS = tuple(x / 2 for x in range(5, 12))
OFF_CENTER_VIEWS = tuple(x / 2 for x in range(6, 12))
OFF_CENTER_SHIFTS = (0.5,)

ROBOT_HALF_DIAGONAL = 1.6
OBSTACLE_HALF_WIDTH = 0.5

# Robot kinematics reference point:
# The planner Node represents the midpoint of the rear axle (not geometric centre).
# For a 2x2 robot, centre is 1.0 from the rear side; rear axle is 0.25 from rear side,
# so rear-axle -> centre offset is 0.75 along the heading direction.
REAR_AXLE_TO_CENTER = 0.75

# =========================
# Experimental turn kinematics (rear-axle midpoint deltas for a 90° turn)
# =========================
# These are rough empirical constants and may be tuned later.
# Each tuple is (forward_along_heading, perpendicular_lateral) magnitudes in grid units.
# Signs are applied by the action type (F/B and L/R) in the planner/simulator.
#
# Provided measurements:
#   FR = (2.75, 3.00)
#   FL = (2.75, 3.25)
#   BR = (3.25, 3.25)
#   BL = (3.25, 3.25)
# TURN_DELTAS = {
#     "FR": (3.3, 3.25),
#     "FL": (2.5, 2.55),
#     "BR": (3.35, 3.25),
#     "BL": (2.55, 2.7),
# }
TURN_DELTAS = {
    "FR": (3.25, 3.25),
    "FL": (2.5, 2.5),
    "BR": (3.25, 3.25),
    "BL": (2.5, 2.5),
}

# Default per-action edge cost for turns.
# Keeping the historical convention that a 90° turn costs roughly (forward + lateral).
TURN_COSTS = {act: d[0] + d[1] for act, d in TURN_DELTAS.items()}

INFLATION_DISTANCE = 0#ROBOT_HALF_DIAGONAL