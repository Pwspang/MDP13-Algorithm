from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Dict, Optional, Any
from collections import deque
import math
import heapq
import time
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from consts import GRID_MAX, GRID_MIN, STEP, STEP_COST_STRAIGHT, OPTIMAL_VIEW, CENTER_VIEWS, OFF_CENTER_VIEWS, OFF_CENTER_SHIFTS, ROBOT_HALF_DIAGONAL, OBSTACLE_HALF_WIDTH, REAR_AXLE_TO_CENTER, TURN_DELTAS, TURN_COSTS, TURN_STEP_DEG, TURN_STEP_RAD, FULL_TURN_DEG, VIEW_ANGLE_DEG, VIEW_K_MIN, VIEW_K_MAX, VIEW_OBSTRUCTION_INFLATION, ROBOT_CAMERA_OFFSET, OBSTACLE_FACE_OFFSET, IMAGE_ANGLE_DEG
POS_ROUND_DP = 4


# Heading convention: non-negative angle in degrees anti-clockwise from EAST.
def fwd(t: int) -> Tuple[float, float]:
    angle = math.radians(t % FULL_TURN_DEG)
    return (math.cos(angle), math.sin(angle))

def left(t: int) -> Tuple[float, float]:
    fx, fy = fwd(t)
    return (-fy, fx)

def right(t: int) -> Tuple[float, float]:
    fx, fy = fwd(t)
    return (fy, -fx)

def dot(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]

def norm(v: Tuple[float, float]) -> float:
    return math.hypot(v[0], v[1])

def point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    denom = abx * abx + aby * aby
    if denom <= 0:
        return math.hypot(px - ax, py - ay)
    u = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    qx = ax + u * abx
    qy = ay + u * aby
    return math.hypot(px - qx, py - qy)

def robot_center(node: "Node") -> Tuple[float, float]:
    fx, fy = fwd(node.t)
    return (
        node.x + REAR_AXLE_TO_CENTER * fx,
        node.y + REAR_AXLE_TO_CENTER * fy,
    )

def robot_camera(node: "Node") -> Tuple[float, float]:
    fx, fy = fwd(node.t)
    return (
        node.x + ROBOT_CAMERA_OFFSET * fx,
        node.y + ROBOT_CAMERA_OFFSET * fy,
    )

def obstacle_image_point(obstacle: "Obstacle") -> Tuple[float, float]:
    out_dx, out_dy = fwd(obstacle.h)
    return (
        obstacle.x + OBSTACLE_FACE_OFFSET * out_dx,
        obstacle.y + OBSTACLE_FACE_OFFSET * out_dy,
    )

def obstacle_face_endpoints(obstacle: "Obstacle") -> Tuple[Tuple[float, float], Tuple[float, float]]:
    img_x, img_y = obstacle_image_point(obstacle)
    lat_dx, lat_dy = left(obstacle.h)
    a = (img_x - OBSTACLE_FACE_OFFSET * lat_dx, img_y - OBSTACLE_FACE_OFFSET * lat_dy)
    b = (img_x + OBSTACLE_FACE_OFFSET * lat_dx, img_y + OBSTACLE_FACE_OFFSET * lat_dy)
    return a, b

def turn_axes(action: str) -> Tuple[float, float]:
    return TURN_DELTAS[action]

def turn_heading_delta(action: str) -> int:
    return TURN_STEP_DEG if action in ("FL", "BR") else -TURN_STEP_DEG

def turn_endpoint_delta(action: str) -> Tuple[float, float]:
    a_axis, b_axis = turn_axes(action)
    return (
        a_axis * math.sin(TURN_STEP_RAD),
        b_axis * (1.0 - math.cos(TURN_STEP_RAD)),
    )


# +
@dataclass(frozen=True)
class Node:
    # Reference point = midpoint of rear axle (not geometric centre).
    x: float
    y: float
    t: int  # heading in degrees

    def __post_init__(self):
        object.__setattr__(self, "x", round(self.x, POS_ROUND_DP))
        object.__setattr__(self, "y", round(self.y, POS_ROUND_DP))
        object.__setattr__(self, "t", int(round(self.t)) % FULL_TURN_DEG)

@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    h: int  # heading angle of the image face in degrees

    def __post_init__(self):
        object.__setattr__(self, "x", round(self.x, POS_ROUND_DP))
        object.__setattr__(self, "y", round(self.y, POS_ROUND_DP))
        object.__setattr__(self, "h", int(round(self.h)) % FULL_TURN_DEG)


# ==========================================================
# 1) Invalid node check (obstacles + boundary inflated)
# ==========================================================
def is_invalid_center(
    x: float,
    y: float,
    obstacles: Iterable[Obstacle],
    *,
    inflation: float = ROBOT_HALF_DIAGONAL,          # inflate boundary + obstacles
    obstacle_half_size: float = OBSTACLE_HALF_WIDTH, # obstacle is 1x1 grid -> half-size 0.5
) -> bool:
    """
    Geometry-only validity check for a robot *centre* point (x,y).
    This is used by:
      - `is_invalid_node()` after converting rear-axle midpoint -> centre
      - `is_turn_safe()` while sampling centre positions along a turn arc
    """
    # Boundary
    if x < GRID_MIN or x > GRID_MAX:
        return True
    if y < GRID_MIN or y > GRID_MAX:
        return True

    forbidden = obstacle_half_size + inflation
    for ob in obstacles:
        if abs(x - ob.x) <= forbidden and abs(y - ob.y) <= forbidden:
            return True

    return False

def is_invalid_node(
    node: Node,
    obstacles: Iterable[Obstacle],
    *,
    inflation: float = ROBOT_HALF_DIAGONAL,          # inflate boundary + obstacles by 1.5 grids
    obstacle_half_size: float = OBSTACLE_HALF_WIDTH, # obstacle is 1x1 grid -> half-size 0.5
) -> bool:
    """
    Invalid iff:
      - robot center violates arena boundary inflated by `inflation`, OR
      - robot center is within inflated square around any obstacle center.

    Note: Node represents the midpoint of the rear axle. We convert to the robot's
    geometric centre (rear axle + REAR_AXLE_TO_CENTER * heading) before checking.

    Obstacle forbidden half-width = obstacle_half_size + inflation.
    """
    x, y = robot_center(node)

    return is_invalid_center(
        x,
        y,
        obstacles,
        inflation=inflation,
        obstacle_half_size=obstacle_half_size,
    )


def is_turn_safe(a: Node, b: Node, action: str, obstacles: Iterable[Obstacle], *, arc_step: float = STEP/5) -> bool:
    obs = list(obstacles)

    # quick reject endpoints (optional if you already do it elsewhere)
    if is_invalid_node(a, obs) or is_invalid_node(b, obs):
        return False

    if action not in TURN_DELTAS:
        return False

    a_axis, b_axis = turn_axes(action)

    fx, fy = fwd(a.t)
    lx, ly = left(a.t)

    sgn_x = 1.0 if action in ("FL", "FR") else -1.0
    sgn_y = 1.0 if action in ("FL", "BL") else -1.0

    approx_len = math.sqrt(max(a_axis, b_axis)**2 + REAR_AXLE_TO_CENTER**2) * TURN_STEP_RAD
    n = max(1, math.ceil(approx_len / arc_step))
    eps = arc_step / 2.0

    heading0 = math.radians(a.t % FULL_TURN_DEG)

    for i in range(n + 1):
        s = i / n
        theta = TURN_STEP_RAD * s

        x_local = sgn_x * a_axis * math.sin(theta)
        y_local = sgn_y * b_axis * (1.0 - math.cos(theta))

        rear_x = a.x + x_local * fx + y_local * lx
        rear_y = a.y + x_local * fy + y_local * ly

        dx_dtheta = sgn_x * a_axis * math.cos(theta)
        dy_dtheta = sgn_y * b_axis * math.sin(theta)
        vel_angle_local = math.atan2(dy_dtheta, dx_dtheta)
        vel_angle = heading0 + vel_angle_local

        # Heading is aligned with velocity for forward actions; opposite for backward actions.
        heading = vel_angle if action in ("FL", "FR") else (vel_angle + math.pi)

        center_x = rear_x + REAR_AXLE_TO_CENTER * math.cos(heading)
        center_y = rear_y + REAR_AXLE_TO_CENTER * math.sin(heading)

        infl = ROBOT_HALF_DIAGONAL + eps
        if is_invalid_center(center_x, center_y, obs, inflation=infl):
            return False

    return True

def is_straight_safe(
    a: Node,
    b: Node,
    obstacles: Iterable[Obstacle],
    *,
    sample_step: float = STEP,
) -> bool:
    obs = list(obstacles)

    if is_invalid_node(a, obs) or is_invalid_node(b, obs):
        return False

    ax, ay = robot_center(a)
    bx, by = robot_center(b)

    seg_len = math.hypot(bx - ax, by - ay)
    n = max(1, math.ceil(seg_len / sample_step))
    eps = sample_step / 2.0

    for i in range(n + 1):
        s = i / n
        cx = ax + s * (bx - ax)
        cy = ay + s * (by - ay)

        infl = ROBOT_HALF_DIAGONAL + eps
        if is_invalid_center(cx, cy, obs, inflation=infl):
            return False

    return True

# ==========================================================
# 2) Neighbor nodes + edge costs (FS/BS/FR/FL/BR/BL)
# ==========================================================
def get_neighbors(
    node: Node,
    *,
    step: float = STEP,
) -> List[Tuple[Node, str]]:
    """
    Return (neighbor, action) for FS/BS/FL/FR/BL/BR (no cost).
    """
    fx, fy = fwd(node.t)
    lx, ly = left(node.t)
    rx, ry = right(node.t)

    out: List[Tuple[Node, str]] = []

    # Straight
    out.append((Node(node.x + step * fx, node.y + step * fy, node.t), "FS"))
    out.append((Node(node.x - step * fx, node.y - step * fy, node.t), "BS"))

    f_fl, p_fl = turn_endpoint_delta("FL")
    f_fr, p_fr = turn_endpoint_delta("FR")
    f_bl, p_bl = turn_endpoint_delta("BL")
    f_br, p_br = turn_endpoint_delta("BR")

    out.append((Node(node.x + f_fl * fx + p_fl * lx, node.y + f_fl * fy + p_fl * ly, node.t + turn_heading_delta("FL")), "FL"))
    out.append((Node(node.x + f_fr * fx + p_fr * rx, node.y + f_fr * fy + p_fr * ry, node.t + turn_heading_delta("FR")), "FR"))
    out.append((Node(node.x - f_bl * fx + p_bl * lx, node.y - f_bl * fy + p_bl * ly, node.t + turn_heading_delta("BL")), "BL"))
    out.append((Node(node.x - f_br * fx + p_br * rx, node.y - f_br * fy + p_br * ry, node.t + turn_heading_delta("BR")), "BR"))

    return out

def get_edge_cost(
    a: Node,
    b: Node,
    action: str,
    obstacles: Iterable[Obstacle],
    c_S: float = STEP_COST_STRAIGHT,
) -> float:
    if action in ("FS", "BS"):
        return c_S if is_straight_safe(a, b, obstacles) else math.inf

    if action in TURN_COSTS:
        return TURN_COSTS[action] if is_turn_safe(a, b, action, obstacles) else math.inf

    return math.inf

# +
# ==========================================================
# 3) Viewing nodes given obstacle node
#    (supports off-centre viewing)
# ==========================================================


def get_viewing_nodes(
    obstacle: Obstacle,
    obstacles: Iterable[Obstacle],
    *,
    center_ks: Tuple[float, ...] = CENTER_VIEWS,
    off_ks: Tuple[float, ...] = OFF_CENTER_VIEWS,
    off_shifts: Tuple[float, ...] = OFF_CENTER_SHIFTS,
) -> List[Node]:
    """
    Candidate viewing nodes built from camera positions around the obstacle image point.
    """
    obs_list = list(obstacles)

    out_dx, out_dy = fwd(obstacle.h)
    lat_dx, lat_dy = left(obstacle.h)
    img_x, img_y = obstacle_image_point(obstacle)
    view_t = (obstacle.h + 180) % FULL_TURN_DEG
    hx, hy = fwd(view_t)

    cand = set()

    def try_add(camera_x: float, camera_y: float):
        rear_x = camera_x - ROBOT_CAMERA_OFFSET * hx
        rear_y = camera_y - ROBOT_CAMERA_OFFSET * hy
        n = Node(rear_x, rear_y, view_t)
        if not is_invalid_node(n, obs_list) and in_view_region(n, obstacle, obstacles=obs_list):
            cand.add(n)

    for k in center_ks:
        try_add(img_x + k * out_dx, img_y + k * out_dy)

    for s in off_shifts:
        for sgn in (+1, -1):
            base_x = img_x + sgn * s * lat_dx
            base_y = img_y + sgn * s * lat_dy
            for k in off_ks:
                try_add(base_x + k * out_dx, base_y + k * out_dy)

    def is_behind_other_obstacle(view: Node) -> bool:
        cam_x, cam_y = robot_camera(view)
        s_view = (cam_x - img_x) * out_dx + (cam_y - img_y) * out_dy
        for other in obs_list:
            if other == obstacle:
                continue

            lat_dist = abs((other.x - img_x) * lat_dx + (other.y - img_y) * lat_dy)
            if lat_dist <= OBSTACLE_HALF_WIDTH:
                s_other = (other.x - img_x) * out_dx + (other.y - img_y) * out_dy
                if 0.0 < s_other < s_view:
                    return True
        return False

    cand = {v for v in cand if not is_behind_other_obstacle(v)}

    return sorted(cand, key=lambda v: viewing_penalty(v, obstacle))


# +
# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------
def heading_turn_distance(t1: int, t2: int) -> float:
    """Angular difference measured in 30° turn units."""
    cw = ((t2 - t1) % FULL_TURN_DEG) / TURN_STEP_DEG
    ccw = ((t1 - t2) % FULL_TURN_DEG) / TURN_STEP_DEG
    return min(cw, ccw)

def camera_turn_displacement(action: str) -> float:
    """
    Endpoint camera displacement magnitude for one turn primitive.
    This depends only on the action and current motion constants.
    """
    a_axis, b_axis = turn_axes(action)

    sgn_x = 1.0 if action in ("FL", "FR") else -1.0
    sgn_y = 1.0 if action in ("FL", "BL") else -1.0
    delta = TURN_STEP_RAD if action in ("FL", "BR") else -TURN_STEP_RAD

    dx = sgn_x * a_axis * math.sin(TURN_STEP_RAD) + ROBOT_CAMERA_OFFSET * (math.cos(delta) - 1.0)
    dy = sgn_y * b_axis * (1.0 - math.cos(TURN_STEP_RAD)) + ROBOT_CAMERA_OFFSET * math.sin(delta)

    return math.hypot(dx, dy)

def camera_to_view_sector_distance(
    node: Node,
    goal_obstacle: Obstacle,
    *,
    k_min: float = VIEW_K_MIN,
    k_max: float = VIEW_K_MAX,
) -> float:
    """
    Exact Euclidean distance from the camera point to the annular sector:
      k_min <= r <= k_max
      and angle from obstacle outward normal <= 30 degrees.
    """
    cam_x, cam_y = robot_camera(node)
    img_x, img_y = obstacle_image_point(goal_obstacle)

    out_dx, out_dy = fwd(goal_obstacle.h)
    lat_dx, lat_dy = left(goal_obstacle.h)

    # Obstacle-local coordinates of the camera point
    rel_x = cam_x - img_x
    rel_y = cam_y - img_y
    u = rel_x * out_dx + rel_y * out_dy
    v = rel_x * lat_dx + rel_y * lat_dy

    r = math.hypot(u, v)
    theta = math.atan2(v, u)

    alpha = math.radians(30.0)

    # Already inside the annular sector
    if (k_min <= r <= k_max) and (abs(theta) <= alpha):
        return 0.0

    candidates = []

    # Distance to the two radial boundary segments at angles +/- alpha
    for sgn in (+1.0, -1.0):
        ang = sgn * alpha
        ca = math.cos(ang)
        sa = math.sin(ang)

        ax = img_x + k_min * (ca * out_dx + sa * lat_dx)
        ay = img_y + k_min * (ca * out_dy + sa * lat_dy)
        bx = img_x + k_max * (ca * out_dx + sa * lat_dx)
        by = img_y + k_max * (ca * out_dy + sa * lat_dy)

        candidates.append(point_to_segment_distance(cam_x, cam_y, ax, ay, bx, by))

    # If angularly inside the sector, nearest point may be on an arc
    if abs(theta) <= alpha:
        if r < k_min:
            candidates.append(k_min - r)
        elif r > k_max:
            candidates.append(r - k_max)

    return min(candidates)

VIEW_REGION_HEURISTIC_GAIN = min(
    STEP_COST_STRAIGHT / STEP,
    *(TURN_COSTS[action] / camera_turn_displacement(action) for action in TURN_COSTS)
)

def heading_angle_diff_deg(a: float, b: float) -> float:
    d = (a - b) % FULL_TURN_DEG
    return min(d, FULL_TURN_DEG - d)

VIEW_REGION_HEADING_GAIN = min(TURN_COSTS.values()) / TURN_STEP_DEG

def view_region_heading_heuristic(node: Node, goal_obstacle: Obstacle) -> float:
    inward_heading = (goal_obstacle.h + 180) % FULL_TURN_DEG
    excess_deg = max(0.0, heading_angle_diff_deg(node.t, inward_heading) - (VIEW_ANGLE_DEG/2 + IMAGE_ANGLE_DEG))
    return VIEW_REGION_HEADING_GAIN * excess_deg

def view_region_heuristic(node: Node, goal_obstacle: Obstacle) -> float:
    return max(
        VIEW_REGION_HEURISTIC_GAIN * camera_to_view_sector_distance(node, goal_obstacle),
        view_region_heading_heuristic(node, goal_obstacle),
    )

def reconstruct_path_and_actions(
    came_from: Dict[Node, Tuple[Node, str]],
    start: Node,
    goal: Node
) -> Tuple[List[Node], List[str]]:
    """
    came_from[v] = (u, action_used_to_go_u_to_v)
    Returns (node_path, action_list), where:
      node_path = [start, ..., goal]
      action_list = [a0, a1, ..., a_{len(node_path)-2}]
    """
    nodes = [goal]
    actions: List[str] = []
    cur = goal
    while cur != start:
        prev, act = came_from[cur]
        actions.append(act)
        nodes.append(prev)
        cur = prev
    nodes.reverse()
    actions.reverse()
    return nodes, actions
    
def invert_actions(actions: List[str]) -> List[str]:
    # Inverse action (to undo a move from node u->v when replaying v->u):
    # - FS <-> BS
    # - FL <-> BL  (forward-left undone by backward-left)
    # - FR <-> BR  (forward-right undone by backward-right)
    inv = {"FS": "BS", "BS": "FS", "FL": "BL", "FR": "BR", "BL": "FL", "BR": "FR"}
    return [inv[a] for a in reversed(actions)]

def cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def point_in_closed_box(
    p: Tuple[float, float],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> bool:
    return (xmin <= p[0] <= xmax) and (ymin <= p[1] <= ymax)


def point_in_closed_triangle(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> bool:
    c1 = cross(a, b, p)
    c2 = cross(b, c, p)
    c3 = cross(c, a, p)

    has_pos = (c1 > 0) or (c2 > 0) or (c3 > 0)
    has_neg = (c1 < 0) or (c2 < 0) or (c3 < 0)
    return not (has_pos and has_neg)


def on_segment(
    a: Tuple[float, float],
    b: Tuple[float, float],
    p: Tuple[float, float],
) -> bool:
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
        and abs(cross(a, b, p)) <= 0
    )


def segments_intersect_closed(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    o1 = cross(p1, p2, q1)
    o2 = cross(p1, p2, q2)
    o3 = cross(q1, q2, p1)
    o4 = cross(q1, q2, p2)

    if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and \
       ((o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)):
        return True

    if abs(o1) <= 0 and on_segment(p1, p2, q1):
        return True
    if abs(o2) <= 0 and on_segment(p1, p2, q2):
        return True
    if abs(o3) <= 0 and on_segment(q1, q2, p1):
        return True
    if abs(o4) <= 0 and on_segment(q1, q2, p2):
        return True

    return False


def square_intersects_triangle(
    tri_c: Tuple[float, float],
    tri_a: Tuple[float, float],
    tri_b: Tuple[float, float],
    square_x: float,
    square_y: float,
    half_width: float = OBSTACLE_HALF_WIDTH,
) -> bool:
    xmin = square_x - half_width
    xmax = square_x + half_width
    ymin = square_y - half_width
    ymax = square_y + half_width

    sq = [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
    ]

    # 1) any square corner inside triangle?
    for p in sq:
        if point_in_closed_triangle(p, tri_c, tri_a, tri_b):
            return True

    # 2) any triangle vertex inside square?
    for p in (tri_c, tri_a, tri_b):
        if point_in_closed_box(p, xmin, xmax, ymin, ymax):
            return True

    # 3) any triangle edge intersects any square edge?
    tri_edges = [(tri_c, tri_a), (tri_a, tri_b), (tri_b, tri_c)]
    sq_edges = [(sq[i], sq[(i + 1) % 4]) for i in range(4)]

    for e1a, e1b in tri_edges:
        for e2a, e2b in sq_edges:
            if segments_intersect_closed(e1a, e1b, e2a, e2b):
                return True

    return False

def in_view_region(
    node: Node, 
    ob: Obstacle, 
    *,
    obstacles: Optional[Iterable[Obstacle]] = None,
    k_min: float = VIEW_K_MIN,
    k_max: float = VIEW_K_MAX,
    view_angle_deg: float = VIEW_ANGLE_DEG,
    obstruction_inflation: float = VIEW_OBSTRUCTION_INFLATION,
) -> bool:
    camera_x, camera_y = robot_camera(node)
    heading_vec = fwd(node.t)
    out_dx, out_dy = fwd(ob.h)
    lat_dx, lat_dy = left(ob.h)
    img_x, img_y = obstacle_image_point(ob)
    face_a, face_b = obstacle_face_endpoints(ob)
    half_angle = math.radians(view_angle_deg) / 2.0
    cos_half_angle = math.cos(half_angle)

    def point_in_outer_sector(px: float, py: float) -> bool:
        vx = px - camera_x
        vy = py - camera_y
        dist = math.hypot(vx, vy)
        if dist > k_max:
            return False
        if dist <= 0:
            return False
        return dot((vx, vy), heading_vec) >= dist * cos_half_angle

    if not point_in_outer_sector(*face_a):
        return False
    if not point_in_outer_sector(*face_b):
        return False

    if point_to_segment_distance(camera_x, camera_y, face_a[0], face_a[1], face_b[0], face_b[1]) < k_min:
        return False

    view_vec = (img_x - camera_x, img_y - camera_y)
    view_dist = norm(view_vec)
    if view_dist <= k_min:
        return False
    if dot(view_vec, heading_vec) < view_dist * cos_half_angle:
        return False

    if dot((out_dx, out_dy), view_vec) > view_dist * math.cos(math.radians(180 - IMAGE_ANGLE_DEG)):
        return False

    camera_horiz = (camera_x - img_x) * out_dx + (camera_y - img_y) * out_dy
    if camera_horiz <= 0:
        return False

    if obstacles is not None:
        tri_c = (camera_x, camera_y)
        blocked_half_width = OBSTACLE_HALF_WIDTH + max(0.0, obstruction_inflation)

        for other in obstacles:
            if other == ob:
                continue

            if square_intersects_triangle(
                tri_c,
                face_a,
                face_b,
                other.x,
                other.y,
                blocked_half_width,
            ):
                return False

    return True


# ----------------------------------------------------------
# A* Planner with memoization + failed-pair caching
# Note: with per-action asymmetric elliptical turn profiles, the graph/costs are not assumed symmetric.
# ----------------------------------------------------------
class AStarPlanner:
    def __init__(self):
        # Successful results
        self.cost_cache: Dict[Tuple[Node, Node], float] = {}
        self.path_cache: Dict[Tuple[Node, Node], List[Node]] = {}
        self.action_cache: Dict[Tuple[Node, Node], List[str]] = {}
        # Successful start->view-region(obstacle) results
        self.view_region_cost_cache: Dict[Tuple[str, Node, Obstacle], float] = {}
        self.view_region_path_cache: Dict[Tuple[str, Node, Obstacle], List[Node]] = {}
        self.view_region_action_cache: Dict[Tuple[str, Node, Obstacle], List[str]] = {}
        self.edge_cost_cache: Dict[Tuple[Node, Node], float] = {}
        # Failed results (no path exists)
        self.failed_cache: set[Tuple[Node, Node]] = set()
        self.view_region_failed_cache: set[Tuple[str, Node, Obstacle]] = set()
        self._obstacles: List[Obstacle] = []
        self._view_region_call_seq: int = 0
        self._cache_lock = threading.RLock()


    def _store_success(
        self,
        start: Node,
        goal: Node,
        path: List[Node],
        actions: List[str],
        cost: float
    ) -> None:
        with self._cache_lock:
            self.cost_cache[(start, goal)] = cost
            self.path_cache[(start, goal)] = path
            self.action_cache[(start, goal)] = actions
            self.failed_cache.discard((start, goal))

    def _store_failed(self, start: Node, goal: Node) -> None:
        with self._cache_lock:
            self.failed_cache.add((start, goal))

    def astar_to_view_region(
        self,
        start: Node,
        goal_obstacle: Obstacle,
        *,
        c_S: float = STEP_COST_STRAIGHT,
        show_progress: bool = True,
        progress_every: int = 10**4,
        cancel_event: Optional[threading.Event] = None,
        search_algorithm: str = "parallel",
    ) -> Optional[Tuple[List[Node], List[str], float]]:
        """
        Search from `start` to ANY pose that satisfies
        `in_view_region(pose, goal_obstacle)`.

        This matches `astar()` except:
        - goal check is region-based (`in_view_region`)
        - `search_algorithm="parallel"` races astar/bfs/dfs and returns first valid result
        - `search_algorithm="astar"` uses the current priority-queue search
        - `search_algorithm="bfs"` uses simple FIFO breadth-first search
        - `search_algorithm="dfs"` uses simple LIFO depth-first search
        """
        search_algorithm = search_algorithm.lower()
        if search_algorithm not in ("parallel", "astar", "bfs", "dfs"):
            raise ValueError("search_algorithm must be 'parallel', 'astar', 'bfs', or 'dfs'.")

        obstacles = self._obstacles
        obs_list = list(obstacles)
        start_goal_key = (search_algorithm, start, goal_obstacle)
        with self._cache_lock:
            self._view_region_call_seq += 1
            call_id = self._view_region_call_seq
        t0 = time.perf_counter()
        prefix = (
            f"[astar_to_view_region #{call_id}] "
            f"algo={search_algorithm} "
            f"start=({start.x:.2f},{start.y:.2f},{start.t}) "
            f"goal=({goal_obstacle.x:.2f},{goal_obstacle.y:.2f},{goal_obstacle.h})"
        )
        if show_progress:
            print(f"{prefix} begin")

        with self._cache_lock:
            cached_success = start_goal_key in self.view_region_cost_cache
            cached_failed = start_goal_key in self.view_region_failed_cache
            if cached_success:
                cached_path = self.view_region_path_cache[start_goal_key]
                cached_actions = self.view_region_action_cache[start_goal_key]
                cached_cost = self.view_region_cost_cache[start_goal_key]

        if cached_success:
            if show_progress:
                dt = time.perf_counter() - t0
                print(f"{prefix} cache-hit success in {dt:.3f}s")
            return cached_path, cached_actions, cached_cost
        if cached_failed:
            if show_progress:
                dt = time.perf_counter() - t0
                print(f"{prefix} cache-hit failed in {dt:.3f}s")
            return None

        if cancel_event is not None and cancel_event.is_set():
            return None

        # Early reject if start invalid
        if is_invalid_node(start, obs_list):
            with self._cache_lock:
                self.view_region_failed_cache.add(start_goal_key)
            if show_progress:
                dt = time.perf_counter() - t0
                print(f"{prefix} rejected invalid-start in {dt:.3f}s")
            return None

        # Already in viewing region
        if in_view_region(start, goal_obstacle, obstacles=obs_list):
            with self._cache_lock:
                self.view_region_path_cache[start_goal_key] = [start]
                self.view_region_action_cache[start_goal_key] = []
                self.view_region_cost_cache[start_goal_key] = 0.0
                self.view_region_failed_cache.discard(start_goal_key)
            if show_progress:
                dt = time.perf_counter() - t0
                print(f"{prefix} already-in-view in {dt:.3f}s")
            return [start], [], 0.0

        if search_algorithm == "parallel":
            local_cancel_event = threading.Event()
            algos = ("astar", "bfs")
            with ThreadPoolExecutor(max_workers=len(algos)) as pool:
                future_to_algo = {
                    pool.submit(
                        self.astar_to_view_region,
                        start,
                        goal_obstacle,
                        c_S=c_S,
                        show_progress=show_progress,
                        progress_every=progress_every,
                        cancel_event=local_cancel_event,
                        search_algorithm=algo,
                    ): algo
                    for algo in algos
                }
                pending = set(future_to_algo.keys())

                while pending:
                    if cancel_event is not None and cancel_event.is_set():
                        local_cancel_event.set()
                        for pf in pending:
                            pf.cancel()
                        return None

                    done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                    if not done:
                        continue

                    for fut in done:
                        try:
                            res = fut.result()
                        except Exception:
                            res = None

                        if res is None:
                            continue

                        path, actions, cost = res
                        with self._cache_lock:
                            self.view_region_path_cache[start_goal_key] = path
                            self.view_region_action_cache[start_goal_key] = actions
                            self.view_region_cost_cache[start_goal_key] = cost
                            self.view_region_failed_cache.discard(start_goal_key)

                        local_cancel_event.set()
                        for pf in pending:
                            pf.cancel()

                        if show_progress:
                            dt = time.perf_counter() - t0
                            print(
                                f"{prefix} winner={future_to_algo[fut]} in {dt:.3f}s "
                                f"cost={cost:.3f} steps={len(actions)}"
                            )
                        return path, actions, cost

            if cancel_event is not None and cancel_event.is_set():
                return None

            with self._cache_lock:
                self.view_region_failed_cache.add(start_goal_key)
            if show_progress:
                dt = time.perf_counter() - t0
                print(f"{prefix} failed in {dt:.3f}s")
            return None

        g_score: Dict[Node, float] = {start: 0.0}
        came_from: Dict[Node, Tuple[Node, str]] = {}
        progress_every = max(1, int(progress_every))
        expanded = 0
        nearest_node = start
        nearest_h = view_region_heuristic(start, goal_obstacle)

        def nearest_summary() -> str:
            return (
                f"nearest=({nearest_node.x:.2f},{nearest_node.y:.2f},{nearest_node.t}) "
                f"h={nearest_h:.3f}"
            )

        if search_algorithm == "astar":
            # Priority queue items: (f, tie, node)
            pq: List[Tuple[float, int, Node]] = []
            tie = 0
            heapq.heappush(pq, (view_region_heuristic(start, goal_obstacle), tie, start))
            closed: set[Node] = set()

            while pq:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                _, _, cur = heapq.heappop(pq)

                if cur in closed:
                    continue
                closed.add(cur)
                expanded += 1
                cur_h = view_region_heuristic(cur, goal_obstacle)
                if cur_h < nearest_h:
                    nearest_node = cur
                    nearest_h = cur_h

                if show_progress and (expanded == 1 or expanded % progress_every == 0):
                    best_g = g_score.get(cur, math.inf)
                    print(
                        f"{prefix} expanded={expanded} "
                        f"frontier={len(pq)} closed={len(closed)} "
                        f"g={best_g:.3f} {nearest_summary()}"
                    )

                if in_view_region(cur, goal_obstacle, obstacles=obs_list):
                    path, actions = reconstruct_path_and_actions(came_from, start, cur)
                    cost = g_score[cur]
                    with self._cache_lock:
                        self.view_region_path_cache[start_goal_key] = path
                        self.view_region_action_cache[start_goal_key] = actions
                        self.view_region_cost_cache[start_goal_key] = cost
                        self.view_region_failed_cache.discard(start_goal_key)
                    if show_progress:
                        dt = time.perf_counter() - t0
                        print(
                            f"{prefix} done in {dt:.3f}s "
                            f"expanded={expanded} cost={cost:.3f} steps={len(actions)}"
                        )
                    return path, actions, cost

                for nxt, action in get_neighbors(cur, step=STEP):
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    edge_key = (cur, nxt)
                    with self._cache_lock:
                        cached_edge_cost = self.edge_cost_cache.get(edge_key)
                    if cached_edge_cost is not None:
                        edge_cost = cached_edge_cost
                    else:
                        edge_cost = get_edge_cost(
                            cur,
                            nxt,
                            action,
                            obs_list,
                            c_S=c_S,
                        )
                        with self._cache_lock:
                            self.edge_cost_cache[edge_key] = edge_cost

                    if not math.isfinite(edge_cost):
                        continue

                    tentative_g = g_score[cur] + edge_cost
                    if tentative_g >= g_score.get(nxt, math.inf):
                        continue

                    came_from[nxt] = (cur, action)
                    g_score[nxt] = tentative_g

                    tie += 1
                    f = tentative_g + view_region_heuristic(nxt, goal_obstacle)
                    heapq.heappush(pq, (f, tie, nxt))
        elif search_algorithm == "bfs":
            q = deque([start])
            seen = {start}

            while q:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                cur = q.popleft()
                expanded += 1
                cur_h = view_region_heuristic(cur, goal_obstacle)
                if cur_h < nearest_h:
                    nearest_node = cur
                    nearest_h = cur_h

                if show_progress and (expanded == 1 or expanded % progress_every == 0):
                    best_g = g_score.get(cur, math.inf)
                    print(
                        f"{prefix} expanded={expanded} "
                        f"frontier={len(q)} seen={len(seen)} "
                        f"g={best_g:.3f} {nearest_summary()}"
                    )

                if in_view_region(cur, goal_obstacle, obstacles=obs_list):
                    path, actions = reconstruct_path_and_actions(came_from, start, cur)
                    cost = g_score[cur]
                    with self._cache_lock:
                        self.view_region_path_cache[start_goal_key] = path
                        self.view_region_action_cache[start_goal_key] = actions
                        self.view_region_cost_cache[start_goal_key] = cost
                        self.view_region_failed_cache.discard(start_goal_key)
                    if show_progress:
                        dt = time.perf_counter() - t0
                        print(
                            f"{prefix} done in {dt:.3f}s "
                            f"expanded={expanded} cost={cost:.3f} steps={len(actions)}"
                        )
                    return path, actions, cost

                for nxt, action in get_neighbors(cur, step=STEP):
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    if nxt in seen:
                        continue
                    edge_key = (cur, nxt)
                    with self._cache_lock:
                        cached_edge_cost = self.edge_cost_cache.get(edge_key)
                    if cached_edge_cost is not None:
                        edge_cost = cached_edge_cost
                    else:
                        edge_cost = get_edge_cost(
                            cur,
                            nxt,
                            action,
                            obs_list,
                            c_S=c_S,
                        )
                        with self._cache_lock:
                            self.edge_cost_cache[edge_key] = edge_cost

                    if not math.isfinite(edge_cost):
                        continue

                    seen.add(nxt)
                    came_from[nxt] = (cur, action)
                    g_score[nxt] = g_score[cur] + edge_cost
                    q.append(nxt)
        else:
            stack = [start]
            seen = {start}

            while stack:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                cur = stack.pop()
                expanded += 1
                cur_h = view_region_heuristic(cur, goal_obstacle)
                if cur_h < nearest_h:
                    nearest_node = cur
                    nearest_h = cur_h

                if show_progress and (expanded == 1 or expanded % progress_every == 0):
                    best_g = g_score.get(cur, math.inf)
                    print(
                        f"{prefix} expanded={expanded} "
                        f"frontier={len(stack)} seen={len(seen)} "
                        f"g={best_g:.3f} {nearest_summary()}"
                    )

                if in_view_region(cur, goal_obstacle, obstacles=obs_list):
                    path, actions = reconstruct_path_and_actions(came_from, start, cur)
                    cost = g_score[cur]
                    with self._cache_lock:
                        self.view_region_path_cache[start_goal_key] = path
                        self.view_region_action_cache[start_goal_key] = actions
                        self.view_region_cost_cache[start_goal_key] = cost
                        self.view_region_failed_cache.discard(start_goal_key)
                    if show_progress:
                        dt = time.perf_counter() - t0
                        print(
                            f"{prefix} done in {dt:.3f}s "
                            f"expanded={expanded} cost={cost:.3f} steps={len(actions)}"
                        )
                    return path, actions, cost

                for nxt, action in reversed(list(get_neighbors(cur, step=STEP))):
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    if nxt in seen:
                        continue
                    edge_key = (cur, nxt)
                    with self._cache_lock:
                        cached_edge_cost = self.edge_cost_cache.get(edge_key)
                    if cached_edge_cost is not None:
                        edge_cost = cached_edge_cost
                    else:
                        edge_cost = get_edge_cost(
                            cur,
                            nxt,
                            action,
                            obs_list,
                            c_S=c_S,
                        )
                        with self._cache_lock:
                            self.edge_cost_cache[edge_key] = edge_cost

                    if not math.isfinite(edge_cost):
                        continue

                    seen.add(nxt)
                    came_from[nxt] = (cur, action)
                    g_score[nxt] = g_score[cur] + edge_cost
                    stack.append(nxt)

        with self._cache_lock:
            self.view_region_failed_cache.add(start_goal_key)
        if show_progress:
            dt = time.perf_counter() - t0
            print(f"{prefix} failed in {dt:.3f}s expanded={expanded}")
        return None

    def clear_caches(self) -> None:
        """Clear all memoized A* results (success + failure caches)."""
        with self._cache_lock:
            self.cost_cache.clear()
            self.path_cache.clear()
            self.action_cache.clear()
            self.view_region_cost_cache.clear()
            self.view_region_path_cache.clear()
            self.view_region_action_cache.clear()
            self.failed_cache.clear()
            self.view_region_failed_cache.clear()
            self.edge_cost_cache.clear()

    def set_obstacles(self, obstacles: Iterable[Obstacle]) -> None:
        self._obstacles = list(obstacles)
        self.clear_caches()
    
    @property
    def obstacles(self) -> List[Obstacle]:
        return self._obstacles


# +
# ---------------------------------------------
# Helper 1: optimal viewing node (centre-aligned, k=4)
# ---------------------------------------------
def optimal_viewing_node(ob: Obstacle, *, k_opt: float = OPTIMAL_VIEW) -> Node:
    """
    Optimal viewing pose based on the obstacle image point and robot camera position.
    """
    out_dx, out_dy = fwd(ob.h)
    view_t = (ob.h + 180) % FULL_TURN_DEG
    hx, hy = fwd(view_t)
    img_x, img_y = obstacle_image_point(ob)
    camera_x = img_x + k_opt * out_dx
    camera_y = img_y + k_opt * out_dy
    return Node(camera_x - ROBOT_CAMERA_OFFSET * hx, camera_y - ROBOT_CAMERA_OFFSET * hy, view_t)

# ---------------------------------------------
# Helper 2: viewing penalty (Euclidean distance to optimal viewing coordinates)
# ---------------------------------------------
def viewing_penalty(view: Node, ob: Obstacle) -> float:
    """
    Penalty = Euclidean distance between the actual camera point and the optimal camera point.
    """
    opt = optimal_viewing_node(ob)
    vx, vy = robot_camera(view)
    ox, oy = robot_camera(opt)
    dx = vx - ox
    dy = vy - oy
    return math.sqrt(dx * dx + dy * dy)


# -

def dp_tsp_hamiltonian_path(
    start: Node,
    planner: AStarPlanner,
    view_obstacles: List[Obstacle],
    *,
    center_ks: Tuple[float, ...] = CENTER_VIEWS,
    off_ks: Tuple[float, ...] = OFF_CENTER_VIEWS,
    off_shifts: Tuple[float, ...] = OFF_CENTER_SHIFTS,
    search_algorithm: str = "parallel",
    time_limit_sec: Optional[float] = None,
) -> Optional[Tuple[List[Obstacle], float]]:
    """
    Greedy obstacle ordering with parallel race per step:
    - From current pose, run `astar_to_view_region(current, obstacle)` for all remaining obstacles
      in parallel.
    - Select the first obstacle that returns a valid path.
    - Cancel the other parallel searches and continue from the selected path's landing pose.

    Returns:
      (obstacle_order, approx_cost)
    Returns None if no obstacle is reachable.
    """
    search_algorithm = search_algorithm.lower()
    if search_algorithm not in ("parallel", "astar", "bfs", "dfs"):
        raise ValueError("search_algorithm must be 'parallel', 'astar', 'bfs', or 'dfs'.")
    if time_limit_sec is not None and time_limit_sec <= 0.0:
        return None

    all_obstacles = planner.obstacles

    filtered: List[Obstacle] = []
    for ob in view_obstacles:
        cands = get_viewing_nodes(
            ob,
            all_obstacles,
            center_ks=center_ks,
            off_ks=off_ks,
            off_shifts=off_shifts,
        )
        if not cands:
            continue
        filtered.append(ob)

    if not filtered:
        return None

    remaining = list(filtered)
    order: List[Obstacle] = []
    total_cost = 0.0
    current = start
    deadline = None if time_limit_sec is None else (time.perf_counter() + time_limit_sec)

    while remaining:
        if deadline is not None and time.perf_counter() >= deadline:
            break

        cancel_event = threading.Event()
        chosen_ob: Optional[Obstacle] = None
        chosen_res: Optional[Tuple[List[Node], List[str], float]] = None
        timed_out = False

        with ThreadPoolExecutor(max_workers=max(1, len(remaining))) as pool:
            future_to_ob = {
                pool.submit(
                    planner.astar_to_view_region,
                    current,
                    ob,
                    show_progress=True,
                    cancel_event=cancel_event,
                    search_algorithm=search_algorithm,
                ): ob
                for ob in remaining
            }
            pending = set(future_to_ob.keys())

            while pending and chosen_ob is None:
                if deadline is None:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                else:
                    rem = max(0.0, deadline - time.perf_counter())
                    done, pending = wait(pending, timeout=rem, return_when=FIRST_COMPLETED)
                    if not done:
                        timed_out = True
                        cancel_event.set()
                        for pf in pending:
                            pf.cancel()
                        break
                for fut in done:
                    ob = future_to_ob[fut]
                    try:
                        res = fut.result()
                    except Exception:
                        res = None

                    if res is None:
                        continue

                    chosen_ob = ob
                    chosen_res = res
                    cancel_event.set()
                    for pf in pending:
                        pf.cancel()
                    break

                if deadline is not None and chosen_ob is None and time.perf_counter() >= deadline:
                    timed_out = True
                    cancel_event.set()
                    for pf in pending:
                        pf.cancel()
                    break

        if timed_out:
            break

        if chosen_ob is None or chosen_res is None:
            break

        seg_nodes, _, seg_cost = chosen_res
        order.append(chosen_ob)
        total_cost += seg_cost
        current = seg_nodes[-1]
        remaining.remove(chosen_ob)

    if not order:
        return None

    return order, total_cost



def plan_overall_path(
    start: Node,
    planner: AStarPlanner,
    *,
    center_ks: Tuple[float, ...] = CENTER_VIEWS,
    off_ks: Tuple[float, ...] = OFF_CENTER_VIEWS,
    off_shifts: Tuple[float, ...] = OFF_CENTER_SHIFTS,
    search_algorithm: str = "parallel",
    tsp_time_limit_sec: Optional[float] = 210,
) -> Optional[Dict[str, Any]]:
    """
    Overall planner:
    - `start` is a robot pose with reference point = rear-axle midpoint (see `Node`).

    Approximate planner (no cartesian product over viewing nodes):
    1) Compute an approximate obstacle visiting order using `dp_tsp_hamiltonian_path(...)`.
    2) Follow that obstacle order, stitching real motion segments with
       `planner.astar_to_view_region(current_pose, obstacle)`.
    3) Add viewing penalty for the achieved viewing pose at each visited obstacle.

    Returns the same result dict shape as before, or None if no obstacle can be visited.
    """
    search_algorithm = search_algorithm.lower()
    if search_algorithm not in ("parallel", "astar", "bfs", "dfs"):
        raise ValueError("search_algorithm must be 'parallel', 'astar', 'bfs', or 'dfs'.")

    all_obstacles = planner.obstacles
    N = len(all_obstacles)
    if N == 0:
        return {
            "visited_obstacles": [],
            "chosen_views_by_obstacle": [],
            "visit_order": [start],
            "full_path_nodes": [start],
            "full_actions": [],
            "travel_cost": 0.0,
            "viewing_penalty": 0.0,
            "total_cost": 0.0,
        }

    tsp_res = dp_tsp_hamiltonian_path(
        start=start,
        planner=planner,
        view_obstacles=all_obstacles,
        center_ks=center_ks,
        off_ks=off_ks,
        off_shifts=off_shifts,
        search_algorithm=search_algorithm,
        time_limit_sec=tsp_time_limit_sec,
    )
    if tsp_res is None:
        return None

    obstacle_order, _ = tsp_res

    full_nodes: List[Node] = [start]
    full_actions: List[str] = []
    visit_order: List[Node] = [start]
    chosen_views_by_obstacle: List[Tuple[Obstacle, Node]] = []

    stitched_travel = 0.0
    view_pen = 0.0

    cur = start
    max_skip_retries = 2
    retry_count: Dict[Obstacle, int] = {ob: 0 for ob in obstacle_order}
    pending_obstacles = list(obstacle_order)

    while pending_obstacles:
        ob = pending_obstacles.pop(0)
        ast = planner.astar_to_view_region(cur, ob, search_algorithm=search_algorithm)
        if ast is None:
            if retry_count[ob] < max_skip_retries:
                retry_count[ob] += 1
                pending_obstacles.append(ob)
            continue
        seg_nodes, seg_actions, seg_cost = ast

        stitched_travel += seg_cost
        full_nodes.extend(seg_nodes[1:])
        full_actions.extend(seg_actions)

        view_node = seg_nodes[-1]
        visit_order.append(view_node)
        chosen_views_by_obstacle.append((ob, view_node))
        view_pen += viewing_penalty(view_node, ob)

        ob_id = all_obstacles.index(ob)  # 0-based ID aligned to planner.obstacles
        full_actions.append(f"SNAP_{ob_id}")
        cur = view_node

    if not chosen_views_by_obstacle:
        return None

    full_actions.append("FIN")

    visited_obstacles = [ob for ob, _ in chosen_views_by_obstacle]
    total_cost = stitched_travel + view_pen

    return {
        "visited_obstacles": visited_obstacles,
        "chosen_views_by_obstacle": chosen_views_by_obstacle,
        "visit_order": visit_order,
        "full_path_nodes": full_nodes,
        "full_actions": full_actions,
        "travel_cost": stitched_travel,
        "viewing_penalty": view_pen,
        "total_cost": total_cost,
    }
