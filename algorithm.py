from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Dict, Optional, Callable, Any
import math
import heapq
import itertools
import random
import time
from consts import GRID_MAX, GRID_MIN, LEFT_TURN_RADIUS, RIGHT_TURN_RADIUS, STEP, STEP_COST_STRAIGHT, STEP_COST_LEFT_TURN, STEP_COST_RIGHT_TURN, OPTIMAL_VIEW, CENTER_VIEWS, OFF_CENTER_VIEWS, OFF_CENTER_SHIFTS, ROBOT_HALF_DIAGONAL, OBSTACLE_HALF_WIDTH, REAR_AXLE_TO_CENTER, TURN_DELTAS, TURN_COSTS, INFLATION_DISTANCE



# Heading convention: 0=E, 1=N, 2=W, 3=S
def fwd(t: int) -> Tuple[int, int]:
    t %= 4
    if t == 0:
        return (1, 0)
    if t == 1:
        return (0, 1)
    if t == 2:
        return (-1, 0)
    return (0, -1)

def left(t: int) -> Tuple[int, int]:
    fx, fy = fwd(t)
    return (-fy, fx)

def right(t: int) -> Tuple[int, int]:
    fx, fy = fwd(t)
    return (fy, -fx)


# +
@dataclass(frozen=True)
class Node:
    # Reference point = midpoint of rear axle (not geometric centre).
    x: float
    y: float
    t: int  # 0..3

    def __post_init__(self):
        # Keep user-friendly floats, but normalize a bit:
        object.__setattr__(self, "x", round(self.x, 2))
        object.__setattr__(self, "y", round(self.y, 2))
        object.__setattr__(self, "t", self.t % 4)

@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    h: int  # face where image is pasted

    def __post_init__(self):
        object.__setattr__(self, "x", round(self.x, 2))
        object.__setattr__(self, "y", round(self.y, 2))
        object.__setattr__(self, "h", self.h % 4)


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
    # Boundary inflation
    
    if x < (GRID_MIN + INFLATION_DISTANCE) or x > (GRID_MAX - INFLATION_DISTANCE):
        return True
    if y < (GRID_MIN + INFLATION_DISTANCE) or y > (GRID_MAX - INFLATION_DISTANCE):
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
    fx, fy = fwd(node.t)
    x = node.x + REAR_AXLE_TO_CENTER * fx
    y = node.y + REAR_AXLE_TO_CENTER * fy

    return is_invalid_center(
        x,
        y,
        obstacles,
        inflation=inflation,
        obstacle_half_size=obstacle_half_size,
    )


def is_turn_safe(a: Node, b: Node, action: str, obstacles: Iterable[Obstacle], R_left: float = LEFT_TURN_RADIUS, R_right: float = RIGHT_TURN_RADIUS, *, arc_step: float = STEP/5) -> bool:
    obs = list(obstacles)

    # quick reject endpoints (optional if you already do it elsewhere)
    if is_invalid_node(a, obs) or is_invalid_node(b, obs):
        return False

    if action not in TURN_DELTAS:
        return False

    # Sample a smooth "quarter-turn" curve in the start frame:
    #   x(theta) =  sgn_x * F * sin(theta)
    #   y(theta) =  sgn_y * P * (1 - cos(theta))
    # where x is along the start heading, y is along the start-left axis.
    F, P = TURN_DELTAS[action]

    fx, fy = fwd(a.t)
    lx, ly = left(a.t)

    sgn_x = 1.0 if action in ("FL", "FR") else -1.0
    sgn_y = 1.0 if action in ("FL", "BL") else -1.0

    approx_len = TURN_COSTS[action]
    n = max(1, math.ceil(approx_len / arc_step))
    eps = (arc_step / 2.0) + 0.005

    heading0 = (a.t % 4) * (math.pi / 2.0)

    for i in range(n + 1):
        s = i / n
        theta = (math.pi / 2.0) * s

        x_local = sgn_x * F * math.sin(theta)
        y_local = sgn_y * P * (1.0 - math.cos(theta))

        rear_x = a.x + x_local * fx + y_local * lx
        rear_y = a.y + x_local * fy + y_local * ly

        dx_dtheta = sgn_x * F * math.cos(theta)
        dy_dtheta = sgn_y * P * math.sin(theta)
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



# ==========================================================
# 2) Neighbor nodes + edge costs (FS/BS/FR/FL/BR/BL)
# ==========================================================
def get_neighbors(
    node: Node,
    *,
    R_left: float = LEFT_TURN_RADIUS,
    R_right: float = RIGHT_TURN_RADIUS,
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

    # Turns (use experimental per-action deltas)
    f_fl, p_fl = TURN_DELTAS["FL"]
    f_fr, p_fr = TURN_DELTAS["FR"]
    f_bl, p_bl = TURN_DELTAS["BL"]
    f_br, p_br = TURN_DELTAS["BR"]

    out.append((Node(node.x + f_fl * fx + p_fl * lx, node.y + f_fl * fy + p_fl * ly, (node.t + 1) % 4), "FL"))
    out.append((Node(node.x + f_fr * fx + p_fr * rx, node.y + f_fr * fy + p_fr * ry, (node.t - 1) % 4), "FR"))
    out.append((Node(node.x - f_bl * fx + p_bl * lx, node.y - f_bl * fy + p_bl * ly, (node.t - 1) % 4), "BL"))
    out.append((Node(node.x - f_br * fx + p_br * rx, node.y - f_br * fy + p_br * ry, (node.t + 1) % 4), "BR"))

    return out

def get_edge_cost(
    a: Node,
    b: Node,
    action: str,
    obstacles: Iterable[Obstacle],
    R_left: float = LEFT_TURN_RADIUS,
    R_right: float = RIGHT_TURN_RADIUS,
    c_S: float = STEP_COST_STRAIGHT,
    c_T_left: float | None = STEP_COST_LEFT_TURN,
    c_T_right: float | None = STEP_COST_RIGHT_TURN,
) -> float:
    # if c_T is None:
    #     c_T = 2.0 * R

    if action in ("FS", "BS"):
        # straight move: valid if both endpoints are valid
        if is_invalid_node(a, obstacles) or is_invalid_node(b, obstacles):
            return math.inf
        return c_S

    if action in TURN_COSTS:
        turn_cost = TURN_COSTS[action]
        return turn_cost if is_turn_safe(a, b, action, obstacles, R_left=R_left, R_right=R_right) else math.inf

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
    Viewing nodes (robot poses) for obstacle (x,y,h).

    - obstacle.h is the face where image is pasted (direction the face points outward)
    - viewing heading is opposite: (h + 2) mod 4

    Candidates:
      1) Center-aligned: (ox + k*out, oy + k*out), k in center_ks
      2) Off-centre: shift laterally by +/-s (s in off_shifts), then add k*out (k in off_ks)

    All candidates are filtered out if invalid, and deduplicated.
    """
    obs_list = list(obstacles)

    out_dx, out_dy = fwd(obstacle.h)     # outward normal direction of image face
    lat_dx, lat_dy = left(obstacle.h)    # lateral (perpendicular) direction
    view_t = (obstacle.h + 2) % 4        # robot faces obstacle
    hx, hy = fwd(view_t)                 # robot heading direction at viewing pose

    cand = set()

    def try_add(center_x: float, center_y: float):
        # Convert desired robot-centre viewing coordinates into rear-axle midpoint coordinates.
        rear_x = center_x - REAR_AXLE_TO_CENTER * hx
        rear_y = center_y - REAR_AXLE_TO_CENTER * hy
        n = Node(rear_x, rear_y, view_t)
        if not is_invalid_node(n, obs_list):
            cand.add(n)

    ox, oy = obstacle.x, obstacle.y

    # Center-aligned candidates
    for k in center_ks:
        try_add(ox + k * out_dx, oy + k * out_dy)

    # Off-centre candidates for each allowed lateral shift
    for s in off_shifts:
        for sgn in (+1, -1):
            base_x = ox + sgn * s * lat_dx
            base_y = oy + sgn * s * lat_dy
            for k in off_ks:
                try_add(base_x + k * out_dx, base_y + k * out_dy)

    # discard viewing nodes "behind" another obstacle
    def is_behind_other_obstacle(view: Node) -> bool:
        # Convert rear-axle pose back to robot centre for geometric comparisons
        fx, fy = fwd(view.t)
        view_cx = view.x + REAR_AXLE_TO_CENTER * fx
        view_cy = view.y + REAR_AXLE_TO_CENTER * fy
        s_view = (view_cx - ox) * out_dx + (view_cy - oy) * out_dy  # out-axis distance to view
        for other in obs_list:
            if other == obstacle:
                continue

            lat_dist = abs((other.x - ox) * lat_dx + (other.y - oy) * lat_dy)
            if lat_dist < 1.5:
                s_other = (other.x - ox) * out_dx + (other.y - oy) * out_dy
                if 0.0 < s_other < s_view:
                    return True
        return False

    cand = {v for v in cand if not is_behind_other_obstacle(v)}

    return sorted(cand, key=lambda v: viewing_penalty(v, obstacle))


# +
# ----------------------------------------------------------
# Helpers
# ----------------------------------------------------------
def heading_turn_distance(t1: int, t2: int) -> int:
    """Minimum number of 90° turns to rotate from t1 to t2 (0..2)."""
    d = (t2 - t1) % 4
    return min(d, 4 - d)

def heuristic(node: Node, goal: Node, *, mu: float, lamda: float) -> float:
    """
    Weighted Manhattan heuristic:
      h = mu*(|dx| + |dy|) + lamda*(min #quarter-turns to match heading)
    """
    dx = abs(node.x - goal.x)
    dy = abs(node.y - goal.y)
    dt = heading_turn_distance(node.t, goal.t)
    return mu * (dx + dy) + lamda * dt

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

def in_view_region(
    node: Node, 
    ob: Obstacle, 
    *,
    obstacles: Optional[Iterable[Obstacle]] = None,
    k_min: float = 4.0, 
    k_max: float = 8.0,
    lat_max: float = 0.25, 
    eps: float = 0
) -> bool:
    # must face the obstacle
    if node.t != (ob.h + 2) % 4:
        return False

    fx, fy = fwd(node.t)
    cx = node.x + REAR_AXLE_TO_CENTER * fx
    cy = node.y + REAR_AXLE_TO_CENTER * fy

    out_dx, out_dy = fwd(ob.h)
    lat_dx, lat_dy = left(ob.h)

    dx, dy = cx - ob.x, cy - ob.y
    k = dx * out_dx + dy * out_dy       # distance along face normal
    s = dx * lat_dx + dy * lat_dy       # lateral offset

    # Base viewing-region check (distance + lateral tolerance)
    if not ((k_min - eps <= k <= k_max + eps) and (abs(s) <= lat_max + eps)):
        return False

    # Line-of-sight obstruction check (other obstacles "in front" of the viewed obstacle)
    #
    # Horizontal axis: obstacle face normal (out_dx, out_dy)
    # Vertical axis: obstacle lateral axis (lat_dx, lat_dy)
    #
    # A viewing pose is considered obstructed if there exists another obstacle q such that:
    #   - q is on the same side of ob as the robot along the horizontal axis, and
    #   - q lies strictly between ob and the robot along that axis, and
    #   - q is within <= 0.5 (lat_max) along the vertical axis from ob.
    if obstacles is not None:
        for other in obstacles:
            if other == ob:
                continue

            vert = abs((other.x - ob.x) * lat_dx + (other.y - ob.y) * lat_dy)
            if vert > (lat_max + eps):
                continue

            horiz = (other.x - ob.x) * out_dx + (other.y - ob.y) * out_dy
            if k > 0.0:
                if 0.0 < horiz < k:
                    return False
            elif k < 0.0:
                return False

    return True

# ----------------------------------------------------------
# A* Planner with memoization + failed-pair caching
# Note: with experimental turn deltas, the graph/costs are not assumed symmetric.
# ----------------------------------------------------------
class AStarPlanner:
    def __init__(self):
        # Successful results
        self.cost_cache: Dict[Tuple[Node, Node], float] = {}
        self.path_cache: Dict[Tuple[Node, Node], List[Node]] = {}
        self.action_cache: Dict[Tuple[Node, Node], List[str]] = {}
        # Successful start->view-region(obstacle) results
        self.view_region_cost_cache: Dict[Tuple[Node, Obstacle], float] = {}
        self.view_region_path_cache: Dict[Tuple[Node, Obstacle], List[Node]] = {}
        self.view_region_action_cache: Dict[Tuple[Node, Obstacle], List[str]] = {}
        self.edge_cost_cache: Dict[Tuple[Node, Node], float] = {}
        # Failed results (no path exists)
        self.failed_cache: set[Tuple[Node, Node]] = set()
        self.view_region_failed_cache: set[Tuple[Node, Obstacle]] = set()
        self._obstacles: List[Obstacle] = []


    def _store_success(
        self,
        start: Node,
        goal: Node,
        path: List[Node],
        actions: List[str],
        cost: float
    ) -> None:
        self.cost_cache[(start, goal)] = cost
        self.path_cache[(start, goal)] = path
        self.action_cache[(start, goal)] = actions
        self.failed_cache.discard((start, goal))

    def _store_failed(self, start: Node, goal: Node) -> None:
        self.failed_cache.add((start, goal))

    def astar(
        self,
        start: Node,
        goal: Node,
        *,
        R_left: float = LEFT_TURN_RADIUS,
        R_right: float = RIGHT_TURN_RADIUS,
        c_S: float = STEP_COST_STRAIGHT,
        c_T_left: Optional[float] = STEP_COST_LEFT_TURN,
        c_T_right: Optional[float] = STEP_COST_RIGHT_TURN,
        mu: float = STEP_COST_STRAIGHT,
        lamda: Optional[float] = None,
    ) -> Optional[Tuple[List[Node], List[str], float]]:
        """
        Returns (path_nodes, path_actions, cost).
        - path_nodes: [start, ..., goal]
        - path_actions: ["FS"/"BS"/"FL"/"FR"/"BL"/"BR", ...] aligned with node steps
        - cost: total edge cost

        Returns None if no finite-cost path exists.

        Memoization:
        - success/failure is stored for (start,goal) only (directed)
        """
        obstacles = self._obstacles
        if start == goal:
            return ([start], [], 0.0)

        if lamda is None:
            lamda = R_left
        if c_T_left is None:
            c_T_left = 2.0 * R_left
        if c_T_right is None:
            c_T_right = 2.0 * R_right

        key = (start, goal)
        if key in self.cost_cache:
            return self.path_cache[key], self.action_cache[key], self.cost_cache[key]
        if key in self.failed_cache:
            return None

        obs_list = list(obstacles)

        # Early reject if start/goal invalid
        if is_invalid_node(start, obs_list) or is_invalid_node(goal, obs_list):
            self._store_failed(start, goal)
            return None

        # g_score: best known cost from start to node
        g_score: Dict[Node, float] = {start: 0.0}
        came_from: Dict[Node, Tuple[Node, str]] = {}

        # Priority queue items: (f, tie, node)
        pq: List[Tuple[float, int, Node]] = []
        tie = 0
        heapq.heappush(pq, (heuristic(start, goal, mu=mu, lamda=lamda), tie, start))

        closed: set[Node] = set()

        while pq:
            _, _, cur = heapq.heappop(pq)

            if cur in closed:
                continue
            closed.add(cur)

            if cur == goal:
                path, actions = reconstruct_path_and_actions(came_from, start, cur)
                cost = g_score[cur]
                self._store_success(start, cur, path, actions, cost)
                return path, actions, cost

            for nxt, action in get_neighbors(cur, R_left=R_left, R_right=R_right, step=STEP):
                key = (cur, nxt)
                if key in self.edge_cost_cache:
                    edge_cost = self.edge_cost_cache[key]
                else:
                    edge_cost = get_edge_cost(
                        cur,
                        nxt,
                        action,
                        obs_list,
                        R_left=R_left,
                        R_right=R_right,
                        c_S=c_S,
                        c_T_left=c_T_left,
                        c_T_right=c_T_right,
                    )
                    self.edge_cost_cache[(cur, nxt)] = edge_cost

                if not math.isfinite(edge_cost):
                    continue

                tentative_g = g_score[cur] + edge_cost
                if tentative_g >= g_score.get(nxt, math.inf):
                    continue

                came_from[nxt] = (cur, action)
                g_score[nxt] = tentative_g

                tie += 1
                f = tentative_g + heuristic(nxt, goal, mu=mu, lamda=lamda)
                heapq.heappush(pq, (f, tie, nxt))

        # No path
        self._store_failed(start, goal)
        return None

    def astar_to_view_region(
        self,
        start: Node,
        goal_obstacle: Obstacle,
        *,
        R_left: float = LEFT_TURN_RADIUS,
        R_right: float = RIGHT_TURN_RADIUS,
        c_S: float = STEP_COST_STRAIGHT,
        c_T_left: Optional[float] = STEP_COST_LEFT_TURN,
        c_T_right: Optional[float] = STEP_COST_RIGHT_TURN,
    ) -> Optional[Tuple[List[Node], List[str], float]]:
        """
        Dijkstra / Uniform-Cost Search from `start` to ANY pose that satisfies
        `in_view_region(pose, goal_obstacle)`.

        This matches `astar()` except:
        - goal check is region-based (`in_view_region`)
        - no heuristic (f = g)
        """
        obstacles = self._obstacles
        obs_list = list(obstacles)
        key = (start, goal_obstacle)

        if key in self.view_region_cost_cache:
            return (
                self.view_region_path_cache[key],
                self.view_region_action_cache[key],
                self.view_region_cost_cache[key],
            )
        if key in self.view_region_failed_cache:
            return None

        # Early reject if start invalid
        if is_invalid_node(start, obs_list):
            self.view_region_failed_cache.add(key)
            return None

        # Already in viewing region
        if in_view_region(start, goal_obstacle, obstacles=obs_list):
            self.view_region_path_cache[key] = [start]
            self.view_region_action_cache[key] = []
            self.view_region_cost_cache[key] = 0.0
            self.view_region_failed_cache.discard(key)
            return [start], [], 0.0

        if c_T_left is None:
            c_T_left = 2.0 * R_left
        if c_T_right is None:
            c_T_right = 2.0 * R_right

        g_score: Dict[Node, float] = {start: 0.0}
        came_from: Dict[Node, Tuple[Node, str]] = {}

        # Priority queue items: (g, tie, node)
        pq: List[Tuple[float, int, Node]] = []
        tie = 0
        heapq.heappush(pq, (0.0, tie, start))

        closed: set[Node] = set()

        while pq:
            _, _, cur = heapq.heappop(pq)

            if cur in closed:
                continue
            closed.add(cur)

            if in_view_region(cur, goal_obstacle, obstacles=obs_list):
                path, actions = reconstruct_path_and_actions(came_from, start, cur)
                cost = g_score[cur]
                self.view_region_path_cache[key] = path
                self.view_region_action_cache[key] = actions
                self.view_region_cost_cache[key] = cost
                self.view_region_failed_cache.discard(key)
                return path, actions, cost

            for nxt, action in get_neighbors(cur, R_left=R_left, R_right=R_right, step=STEP):
                key = (cur, nxt)
                if key in self.edge_cost_cache:
                    edge_cost = self.edge_cost_cache[key]
                else:
                    edge_cost = get_edge_cost(
                        cur,
                        nxt,
                        action,
                        obs_list,
                        R_left=R_left,
                        R_right=R_right,
                        c_S=c_S,
                        c_T_left=c_T_left,
                        c_T_right=c_T_right,
                    )
                    self.edge_cost_cache[(cur, nxt)] = edge_cost

                if not math.isfinite(edge_cost):
                    continue

                tentative_g = g_score[cur] + edge_cost
                if tentative_g >= g_score.get(nxt, math.inf):
                    continue

                came_from[nxt] = (cur, action)
                g_score[nxt] = tentative_g

                tie += 1
                heapq.heappush(pq, (tentative_g, tie, nxt))

        self.view_region_failed_cache.add(key)
        return None

    def clear_caches(self) -> None:
        """Clear all memoized A* results (success + failure caches)."""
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
    Optimal viewing pose for obstacle centre (ob.x, ob.y) with face direction ob.h:
      - position: (ob.x, ob.y) + k_opt * fwd(ob.h)
      - heading: opposite of obstacle face direction = (ob.h + 2) mod 4
    """
    out_dx, out_dy = fwd(ob.h)
    view_t = (ob.h + 2) % 4
    hx, hy = fwd(view_t)
    center_x = ob.x + k_opt * out_dx
    center_y = ob.y + k_opt * out_dy
    return Node(center_x - REAR_AXLE_TO_CENTER * hx, center_y - REAR_AXLE_TO_CENTER * hy, view_t)

# ---------------------------------------------
# Helper 2: viewing penalty (Euclidean distance to optimal viewing coordinates)
# ---------------------------------------------
def viewing_penalty(view: Node, ob: Obstacle) -> float:
    """
    Penalty = Euclidean distance between (view.x, view.y) and the optimal viewing position.
    (Heading is ignored for penalty, per your spec.)
    """
    opt = optimal_viewing_node(ob)
    dx = view.x - opt.x
    dy = view.y - opt.y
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
) -> Optional[Tuple[List[Obstacle], float]]:
    """
    Held–Karp DP for an approximate minimum-cost Hamiltonian PATH over obstacles:
      start -> visit each obstacle exactly once (no return to start)

    Distance model (per your spec):
    - dist(start, obstacle j) = cost from `astar_to_view_region(start, obstacle_j)`
    - dist(obstacle i, obstacle j) = Manhattan distance between each obstacle's FIRST viewing node
      returned by `get_viewing_nodes(...)`.

    Returns:
      (obstacle_order, approx_cost)
    Returns None if no finite-cost visit order exists.
    """
    all_obstacles = planner.obstacles

    filtered: List[Obstacle] = []
    first_views: List[Node] = []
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
        first_views.append(cands[0])

    n = len(filtered)
    if n == 0:
        return None

    # ---- start -> obstacle costs from Dijkstra-to-region ----
    dist_start = [math.inf] * n
    for j in range(n):
        res = planner.astar_to_view_region(start, filtered[j])
        if res is not None:
            _, _, c = res
            dist_start[j] = c

    if all(not math.isfinite(d) for d in dist_start):
        return None

    # ---- obstacle -> obstacle costs from Manhattan(first_view_i, first_view_j) ----
    dist = [[math.inf] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            a = first_views[i]
            b = first_views[j]
            d = abs(a.x - b.x) + abs(a.y - b.y)
            dist[i][j] = d
            dist[j][i] = d

    # ---- Held–Karp DP for PATH (no cycle) ----
    size = 2 ** n
    full = (2 ** n) - 1

    dp = [[math.inf] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]

    # init: mask with only j visited
    for j in range(n):
        mask = 2 ** j
        dp[mask][j] = dist_start[j]
        parent[mask][j] = -1

    # transitions
    for mask in range(size):
        for j in range(n):
            bj = 2 ** j
            if (mask & bj) == 0:
                continue
            cur_cost = dp[mask][j]
            if not math.isfinite(cur_cost):
                continue

            for k in range(n):
                bk = 2 ** k
                if (mask & bk) != 0:
                    continue
                edge = dist[j][k]
                if not math.isfinite(edge):
                    continue

                new_mask = mask | bk
                cand = cur_cost + edge
                if cand < dp[new_mask][k]:
                    dp[new_mask][k] = cand
                    parent[new_mask][k] = j

    # best endpoint (path, not cycle)
    best_end = -1
    best_cost = math.inf
    for j in range(n):
        if dp[full][j] < best_cost:
            best_cost = dp[full][j]
            best_end = j

    if best_end == -1 or not math.isfinite(best_cost):
        return None

    # ---- reconstruct permutation ----
    perm_idx: List[int] = []
    mask = full
    j = best_end
    while j != -1:
        perm_idx.append(j)
        pj = parent[mask][j]
        mask = mask - (2 ** j)   # clear bit j
        j = pj
    perm_idx.reverse()

    order = [filtered[i] for i in perm_idx]
    return order, best_cost



def plan_overall_path(
    start: Node,
    planner: AStarPlanner,
    *,
    center_ks: Tuple[float, ...] = CENTER_VIEWS,
    off_ks: Tuple[float, ...] = OFF_CENTER_VIEWS,
    off_shifts: Tuple[float, ...] = OFF_CENTER_SHIFTS,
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
        ast = planner.astar_to_view_region(cur, ob)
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
