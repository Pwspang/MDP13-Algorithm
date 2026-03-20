import pygame
import sys
import os
import time
import math
import json
from http.client import RemoteDisconnected
from urllib import error as urlerror
from urllib import request as urlrequest
from typing import Optional, Any
import random

# Append current directory to path to ensure imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# MyAlgorithm modules
from algorithm import Obstacle, Node, fwd, left, right, turn_axes, turn_endpoint_delta, turn_heading_delta, obstacle_face_endpoints
from consts import GRID_WIDTH, GRID_HEIGHT, GRID_MIN, GRID_MAX, STEP, Orientation, REAR_AXLE_TO_CENTER, TURN_COSTS, TURN_STEP_RAD, FULL_TURN_DEG, VIEW_ANGLE_DEG, VIEW_K_MIN, VIEW_K_MAX
from testing import get_random_map

# Constants for Visualization
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
BLOCK_SIZE = SCREEN_WIDTH // GRID_WIDTH  # scale 20x20 grid to screen
ROBOT_SIZE = BLOCK_SIZE * 2
ROBOT_HALF = ROBOT_SIZE // 2
OBSTACLE_SIZE = BLOCK_SIZE

# Animation tuning
SUBSTEPS_STRAIGHT = 6
SUBSTEPS_TURN = 24  # slower turns
SNAP_HOLD_FRAMES = 15
FIN_HOLD_FRAMES = 20
FPS = 30
VALIDATE_ACTION_NODE_ALIGNMENT = True

# Rough real-world timing model (grid-units/sec, seconds)
V_STRAIGHT = 2.0
V_TURN = 1.0
T_SNAP = 5.0
T_CMD = 1.0

# Colors (high-contrast dark mode)
COLOR_BG = (12, 12, 16)         # Near black
COLOR_GRID = (45, 45, 60)       # Dark grid lines
COLOR_OBSTACLE = (200, 200, 200) # Light gray obstacles
COLOR_ROBOT = (0, 220, 140)     # Bright teal-green
COLOR_PATH = (80, 160, 255)     # Bright blue
COLOR_START = (120, 220, 255)   # Cyan
COLOR_FACE = (255, 120, 120)    # Soft red
COLOR_FLASH = (255, 255, 255)   # White
COLOR_SNAP_TEXT = (255, 220, 80) # Amber
COLOR_START_ZONE = (30, 30, 45) # Dark slate for 4x4 start zone
COLOR_VIEW_OUTER = (255, 220, 40, 70)  # Translucent yellow annular sector
COLOR_VIEW_INNER = (255, 80, 80, 90)   # Translucent red blind zone
COLOR_SNAP_TRIANGLE = (64, 224, 208, 100)  # Translucent turquoise

# UI toggles
DRAW_PATH = False
AUTO_CLOSE_AFTER_FIN = True
BACKEND_URL = "http://127.0.0.1:5001/path"
BACKEND_TIMEOUT_SEC = 240
BACKEND_RETRIES = 2
BACKEND_RETRY_DELAY_SEC = 0.25

class Simulator:
    def __init__(self, obstacles, robot_x, robot_y, robot_dir):
        self.obstacles_data = obstacles
        self.robot_x = robot_x
        self.robot_y = robot_y
        self.robot_dir = robot_dir

        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption('MyAlgorithm Simulator')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 12)
        self.snap_font = pygame.font.SysFont('Arial', 20, bold=True)

        # Initialize obstacle objects + id mappings
        self.obstacles = [
            Obstacle(ob['x'], ob['y'], int(ob['d'])) for ob in self.obstacles_data
        ]
        self.obstacle_id_by_obstacle = {
            obstacle: int(raw["id"]) for obstacle, raw in zip(self.obstacles, self.obstacles_data)
        }
        self.obstacle_by_id = {
            int(raw["id"]): obstacle for obstacle, raw in zip(self.obstacles, self.obstacles_data)
        }

    def _grid_point_to_screen_int(self, grid_x: float, grid_y: float) -> tuple[int, int]:
        sx, sy = self.to_screen_coords(grid_x, grid_y)
        return int(round(sx)), int(round(sy))

    def _camera_pose(self, x_grid: float, y_grid: float, theta_rad: float) -> tuple[float, float]:
        return (
            x_grid + REAR_AXLE_TO_CENTER * math.cos(theta_rad),
            y_grid + REAR_AXLE_TO_CENTER * math.sin(theta_rad),
        )

    def _sector_polygon_points(
        self,
        center_x: float,
        center_y: float,
        heading_rad: float,
        radius: float,
        *,
        segments: int = 24,
    ) -> list[tuple[int, int]]:
        half_angle = math.radians(VIEW_ANGLE_DEG / 2.0)
        points = [self._grid_point_to_screen_int(center_x, center_y)]
        for i in range(segments + 1):
            frac = i / segments
            angle = heading_rad - half_angle + (2.0 * half_angle * frac)
            px = center_x + radius * math.cos(angle)
            py = center_y + radius * math.sin(angle)
            points.append(self._grid_point_to_screen_int(px, py))
        return points

    def _annular_sector_polygon_points(
        self,
        center_x: float,
        center_y: float,
        heading_rad: float,
        inner_radius: float,
        outer_radius: float,
        *,
        segments: int = 24,
    ) -> list[tuple[int, int]]:
        half_angle = math.radians(VIEW_ANGLE_DEG / 2.0)
        points: list[tuple[int, int]] = []
        for i in range(segments + 1):
            frac = i / segments
            angle = heading_rad - half_angle + (2.0 * half_angle * frac)
            px = center_x + outer_radius * math.cos(angle)
            py = center_y + outer_radius * math.sin(angle)
            points.append(self._grid_point_to_screen_int(px, py))
        for i in range(segments, -1, -1):
            frac = i / segments
            angle = heading_rad - half_angle + (2.0 * half_angle * frac)
            px = center_x + inner_radius * math.cos(angle)
            py = center_y + inner_radius * math.sin(angle)
            points.append(self._grid_point_to_screen_int(px, py))
        return points

    def draw_camera_view_area(self, x_grid: float, y_grid: float, theta_rad: float):
        camera_x, camera_y = self._camera_pose(x_grid, y_grid, theta_rad)
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)

        outer_points = self._annular_sector_polygon_points(
            camera_x,
            camera_y,
            theta_rad,
            VIEW_K_MIN,
            VIEW_K_MAX,
        )
        inner_points = self._sector_polygon_points(
            camera_x,
            camera_y,
            theta_rad,
            VIEW_K_MIN,
        )

        if len(outer_points) >= 3:
            pygame.draw.polygon(overlay, COLOR_VIEW_OUTER, outer_points)
        if len(inner_points) >= 3:
            pygame.draw.polygon(overlay, COLOR_VIEW_INNER, inner_points)

        self.screen.blit(overlay, (0, 0))
        return camera_x, camera_y

    def draw_snap_triangle(self, camera_x: float, camera_y: float, obstacle_id: int):
        obstacle = self.obstacle_by_id.get(obstacle_id)
        if obstacle is None:
            return

        face_a, face_b = obstacle_face_endpoints(obstacle)
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        tri_points = [
            self._grid_point_to_screen_int(camera_x, camera_y),
            self._grid_point_to_screen_int(*face_a),
            self._grid_point_to_screen_int(*face_b),
        ]
        pygame.draw.polygon(overlay, COLOR_SNAP_TRIANGLE, tri_points)
        self.screen.blit(overlay, (0, 0))

    def to_screen_coords(self, grid_x, grid_y):
        """
        Convert grid coordinates to screen pixels.
        grid_x, grid_y are continuous (float) in [GRID_MIN, GRID_MAX].
        """
        screen_x = (grid_x - GRID_MIN) * BLOCK_SIZE
        screen_y = (GRID_MAX - grid_y) * BLOCK_SIZE
        return screen_x, screen_y

    def draw_grid(self):
        # Include the border lines (0..GRID_WIDTH and 0..GRID_HEIGHT).
        for i in range(GRID_WIDTH + 1):
            x = i * BLOCK_SIZE
            if x >= SCREEN_WIDTH:
                x = SCREEN_WIDTH - 1
            pygame.draw.line(self.screen, COLOR_GRID, (x, 0), (x, SCREEN_HEIGHT - 1))
        for i in range(GRID_HEIGHT + 1):
            y = i * BLOCK_SIZE
            if y >= SCREEN_HEIGHT:
                y = SCREEN_HEIGHT - 1
            pygame.draw.line(self.screen, COLOR_GRID, (0, y), (SCREEN_WIDTH - 1, y))

    def draw_start_zone(self):
        # Bottom-left 4x4 grid cells (x in [0,4), y in [0,4))
        top_left_x, top_left_y = self.to_screen_coords(0, 4)
        rect = pygame.Rect(top_left_x, top_left_y, 4 * BLOCK_SIZE, 4 * BLOCK_SIZE)
        pygame.draw.rect(self.screen, COLOR_START_ZONE, rect)

    def draw_obstacles(self):
        for ob in self.obstacles_data:
            ox, oy = ob['x'], ob['y']
            # obstacle is 1x1 centered at (ox, oy)
            top_left_x, top_left_y = self.to_screen_coords(ox - 0.5, oy + 0.5)

            rect = pygame.Rect(top_left_x, top_left_y, OBSTACLE_SIZE, OBSTACLE_SIZE)
            pygame.draw.rect(self.screen, COLOR_OBSTACLE, rect)

            # Direction indicator
            cx = top_left_x + OBSTACLE_SIZE // 2
            cy = top_left_y + OBSTACLE_SIZE // 2
            start_pos = (cx, cy)
            angle = math.radians(int(ob["d"]) % FULL_TURN_DEG)
            dir_x = math.cos(angle)
            dir_y = math.sin(angle)
            scale = (OBSTACLE_SIZE / 2) / max(abs(dir_x), abs(dir_y), 1e-9)
            end_pos = (
                int(round(cx + dir_x * scale)),
                int(round(cy - dir_y * scale)),
            )

            pygame.draw.line(self.screen, COLOR_FACE, start_pos, end_pos, 3)

            # Draw ID (0-based)
            text = self.font.render(str(ob['id']), True, (255, 255, 255))
            self.screen.blit(text, (top_left_x + 5, top_left_y + 5))

    def draw_robot(self, x_grid, y_grid, direction):
        # Node poses are rear-axle midpoints; convert to geometric centre for rendering.
        if isinstance(direction, (int, Orientation)):
            t = int(direction) % FULL_TURN_DEG
            grid_angle = math.radians(t)
        else:
            grid_angle = float(direction)

        center_x_grid = x_grid + REAR_AXLE_TO_CENTER * math.cos(grid_angle)
        center_y_grid = y_grid + REAR_AXLE_TO_CENTER * math.sin(grid_angle)
        x, y = self.to_screen_coords(center_x_grid, center_y_grid)
        center = (int(round(x)), int(round(y)))

        base = pygame.Surface((ROBOT_SIZE, ROBOT_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(base, COLOR_ROBOT, pygame.Rect(0, 0, ROBOT_SIZE, ROBOT_SIZE))
        # `grid_angle` uses math coords (x right, y up, CCW+). Pygame rotation is CCW+ on screen.
        rotated = pygame.transform.rotate(base, math.degrees(grid_angle))
        rect = rotated.get_rect(center=center)
        self.screen.blit(rotated, rect)

        # Direction indicator (support continuous angles in radians)
        end_x = center[0] + math.cos(grid_angle) * ROBOT_HALF
        end_y = center[1] - math.sin(grid_angle) * ROBOT_HALF

        pygame.draw.line(
            self.screen,
            (255, 255, 0),
            center,
            (int(round(end_x)), int(round(end_y))),
            3,
        )
        return center

    def _backend_payload(self):
        # Backend expects planner coordinates (rear-axle midpoint), not geometric centre.
        t0 = int(self.robot_dir)
        fx0, fy0 = fwd(t0)
        start_rear_x = self.robot_x - REAR_AXLE_TO_CENTER * fx0
        start_rear_y = self.robot_y - REAR_AXLE_TO_CENTER * fy0

        return {
            "obstacles": [
                {
                    "id": int(ob["id"]),
                    "x": float(ob["x"]),
                    "y": float(ob["y"]),
                    "h": int(ob["d"]),
                }
                for ob in self.obstacles_data
            ],
            "robot": {
                "x": float(start_rear_x),
                "y": float(start_rear_y),
                "h": t0,
            },
        }

    @staticmethod
    def _node_from_json(raw: dict[str, Any]) -> Node:
        return Node(float(raw["x"]), float(raw["y"]), int(raw["h"]))

    def _call_backend_path_finding(self):
        req_body = json.dumps(self._backend_payload()).encode("utf-8")
        req = urlrequest.Request(
            BACKEND_URL,
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        last_exc: Exception | None = None
        for attempt in range(1, BACKEND_RETRIES + 1):
            try:
                with urlrequest.urlopen(req, timeout=BACKEND_TIMEOUT_SEC) as resp:
                    resp_text = resp.read().decode("utf-8")
                break
            except RemoteDisconnected as exc:
                last_exc = exc
                if attempt < BACKEND_RETRIES:
                    time.sleep(BACKEND_RETRY_DELAY_SEC)
                    continue
                raise RuntimeError(
                    "Backend closed the connection without responding. "
                    "Ensure the Flask backend is running and not restarting."
                ) from exc
            except urlerror.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Backend HTTP error {exc.code}: {detail}") from exc
            except urlerror.URLError as exc:
                last_exc = exc
                if attempt < BACKEND_RETRIES:
                    time.sleep(BACKEND_RETRY_DELAY_SEC)
                    continue
                raise RuntimeError(f"Backend connection error: {exc.reason}") from exc
        else:
            raise RuntimeError("Backend request failed unexpectedly.") from last_exc

        try:
            parsed = json.loads(resp_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Backend returned invalid JSON: {resp_text}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError("Backend response must be a JSON object.")
        if parsed.get("error") is not None:
            raise RuntimeError(f"Backend error: {parsed.get('error')}")

        data = parsed.get("data")
        if data is None:
            raise RuntimeError("Backend returned no feasible path (data is null).")
        if not isinstance(data, dict):
            raise RuntimeError("Backend 'data' field must be a JSON object.")

        chosen_views_by_obstacle = []
        for item in data.get("chosen_views_by_obstacle", []):
            obstacle_raw = item.get("obstacle", {})
            view_raw = item.get("view", {})
            if "id" not in obstacle_raw:
                raise RuntimeError("Backend response missing obstacle id in chosen_views_by_obstacle.")
            ob_id = int(obstacle_raw["id"])
            obstacle = self.obstacle_by_id.get(ob_id)
            if obstacle is None:
                obstacle = Obstacle(
                    float(obstacle_raw["x"]),
                    float(obstacle_raw["y"]),
                    int(obstacle_raw["h"]),
                )
                self.obstacle_by_id[ob_id] = obstacle
                self.obstacle_id_by_obstacle[obstacle] = ob_id
            chosen_views_by_obstacle.append((obstacle, self._node_from_json(view_raw)))

        visited_obstacles = []
        for obstacle_raw in data.get("visited_obstacles", []):
            obstacle = None
            if "id" in obstacle_raw:
                obstacle = self.obstacle_by_id.get(int(obstacle_raw["id"]))
            if obstacle is None:
                obstacle = Obstacle(
                    float(obstacle_raw["x"]),
                    float(obstacle_raw["y"]),
                    int(obstacle_raw["h"]),
                )
            visited_obstacles.append(obstacle)

        return {
            "visited_obstacles": visited_obstacles,
            "chosen_views_by_obstacle": chosen_views_by_obstacle,
            "visit_order": [self._node_from_json(node_raw) for node_raw in data.get("visit_order", [])],
            "full_path_nodes": [self._node_from_json(node_raw) for node_raw in data.get("full_path_nodes", [])],
            "full_actions": [str(a) for a in data.get("full_actions", [])],
            "travel_cost": float(data.get("travel_cost", 0.0)),
            "viewing_penalty": float(data.get("viewing_penalty", 0.0)),
            "total_cost": float(data.get("total_cost", 0.0)),
        }

    def start_simulation(self):
        print("Starting Simulation...")
        start_time = time.time()
        result = self._call_backend_path_finding()

        duration = time.time() - start_time

        optimal_path = result["full_path_nodes"]
        distance = result["travel_cost"]
        actions = result.get("full_actions", [])
        print(f"Path received from backend in {duration:.4f}s. Total Cost: {distance}")

        # Map viewing nodes to obstacle IDs (0-based, aligned to planner.obstacles order)
        snap_map: dict[Node, int] = {}
        for ob, view in result["chosen_views_by_obstacle"]:
            ob_id = self.obstacle_id_by_obstacle.get(ob)
            if ob_id is None:
                raise RuntimeError(f"Unknown obstacle in backend response: {ob}")
            snap_map[view] = ob_id

        # Build animation frames from actions (smooth arc for turns)
        def heading_to_angle(t: int) -> float:
            return math.radians(t % FULL_TURN_DEG)

        def expected_next_pose(a: Node, act: str) -> Optional[Node]:
            """Match the exact endpoint math in MyAlgorithm/algorithm.py get_neighbors()."""
            fx, fy = fwd(a.t)
            lx, ly = left(a.t)
            rx, ry = right(a.t)

            if act == "FS":
                return Node(a.x + STEP * fx, a.y + STEP * fy, a.t)
            if act == "BS":
                return Node(a.x - STEP * fx, a.y - STEP * fy, a.t)
            if act == "FL":
                f, p = turn_endpoint_delta("FL")
                return Node(
                    a.x + f * fx + p * lx,
                    a.y + f * fy + p * ly,
                    a.t + turn_heading_delta("FL"),
                )
            if act == "FR":
                f, p = turn_endpoint_delta("FR")
                return Node(
                    a.x + f * fx + p * rx,
                    a.y + f * fy + p * ry,
                    a.t + turn_heading_delta("FR"),
                )
            if act == "BL":
                f, p = turn_endpoint_delta("BL")
                return Node(
                    a.x - f * fx + p * lx,
                    a.y - f * fy + p * ly,
                    a.t + turn_heading_delta("BL"),
                )
            if act == "BR":
                f, p = turn_endpoint_delta("BR")
                return Node(
                    a.x - f * fx + p * rx,
                    a.y - f * fy + p * ry,
                    a.t + turn_heading_delta("BR"),
                )
            return None

        # Build smooth animation frames that are anchored to the exact node sequence
        # returned by MyAlgorithm/algorithm.py (prevents drift from trig accumulation).
        frames = []
        snap_events: dict[int, int] = {}
        fin_events: set[int] = set()

        if not optimal_path:
            print("Empty path returned.")
            return

        node_i = 0
        cur_node = optimal_path[node_i]
        frames.append((cur_node.x, cur_node.y, heading_to_angle(cur_node.t)))

        move_actions = {"FS", "BS", "FL", "FR", "BL", "BR"}

        for act in actions:
            if act == "FIN":
                break

            # MyAlgorithm/algorithm.py emits "SNAP_{ob_id}" (0-based).
            # Keep backward-compat for a bare "SNAP" by mapping the current viewing node.
            if act == "SNAP" or act.startswith("SNAP_"):
                snap_id = None  # type: Optional[int]
                if act == "SNAP":
                    snap_id = snap_map.get(cur_node)
                else:
                    try:
                        snap_id = int(act.split("_", 1)[1])
                    except (IndexError, ValueError):
                        snap_id = None

                if snap_id is not None:
                    # Map internal (planner) obstacle index -> displayed obstacle id.
                    if 0 <= snap_id < len(self.obstacles_data):
                        snap_id = int(self.obstacles_data[snap_id]["id"])
                    for _ in range(SNAP_HOLD_FRAMES):
                        frames.append((cur_node.x, cur_node.y, heading_to_angle(cur_node.t)))
                        snap_events[len(frames) - 1] = snap_id
                continue

            if act not in move_actions:
                continue

            if node_i + 1 >= len(optimal_path):
                # Defensive: actions list should not outnumber node transitions.
                break

            a = optimal_path[node_i]
            b = optimal_path[node_i + 1]

            if VALIDATE_ACTION_NODE_ALIGNMENT:
                exp = expected_next_pose(a, act)
                if exp is not None:
                    if b != exp:
                        print(
                            "WARNING: action/node mismatch:",
                            f"act={act}",
                            f"a=({a.x},{a.y},{a.t})",
                            f"b=({b.x},{b.y},{b.t})",
                            f"expected=({exp.x},{exp.y},{exp.t})",
                        )

            if act in ("FS", "BS"):
                # Straight segment: linear interpolation from a -> b.
                a_theta = heading_to_angle(a.t)
                for i in range(1, SUBSTEPS_STRAIGHT + 1):
                    t = i / SUBSTEPS_STRAIGHT
                    nx = a.x + (b.x - a.x) * t
                    ny = a.y + (b.y - a.y) * t
                    frames.append((nx, ny, a_theta))

            else:
                # Turn segment: sample the same 30-degree arc as the planner.
                a_axis, b_axis = turn_axes(act)
                fx, fy = fwd(a.t)
                lx, ly = left(a.t)
                sgn_x = 1.0 if act in ("FL", "FR") else -1.0
                sgn_y = 1.0 if act in ("FL", "BL") else -1.0

                sign = 1 if act in ("FL", "BR") else -1
                a_theta = heading_to_angle(a.t)
                b_theta = heading_to_angle(b.t)

                for i in range(1, SUBSTEPS_TURN + 1):
                    s = i / SUBSTEPS_TURN
                    theta = TURN_STEP_RAD * s
                    x_local = sgn_x * a_axis * math.sin(theta)
                    y_local = sgn_y * b_axis * (1.0 - math.cos(theta))
                    nx = a.x + x_local * fx + y_local * lx
                    ny = a.y + x_local * fy + y_local * ly
                    ntheta = a_theta + sign * TURN_STEP_RAD * s
                    frames.append((nx, ny, ntheta))

                # Force exact end pose to match algorithm nodes.
                frames.append((b.x, b.y, b_theta))

            node_i += 1
            cur_node = b

        # Hold on the final pose to show FIN.
        if frames:
            last_x, last_y, last_theta = frames[-1]
            for _ in range(FIN_HOLD_FRAMES):
                frames.append((last_x, last_y, last_theta))
                fin_events.add(len(frames) - 1)

        # Estimate travel time from the action sequence (independent of animation smoothness).
        travel_time = 0.0
        for act in actions:
            if act == "FIN":
                break

            # Per-action transmission / command latency.
            if act in ("FS", "BS", "FL", "FR", "BL", "BR") or act == "SNAP" or act.startswith("SNAP_"):
                travel_time += T_CMD

            if act in ("FS", "BS"):
                travel_time += STEP / V_STRAIGHT
            elif act in ("FL", "FR", "BL", "BR"):
                travel_time += TURN_COSTS[act] / V_TURN
            elif act == "SNAP" or act.startswith("SNAP_"):
                travel_time += T_SNAP

        total_time = duration + travel_time
        print(f"Estimated travel time (timing model): {travel_time:.2f}s")
        print(f"Estimated total time (compute + travel): {total_time:.2f}s")
        visited = result.get("visited_obstacles")
        if not visited:
            visited = [ob for ob, _ in result.get("chosen_views_by_obstacle", [])]
        print(f"Visited obstacles: {len(visited)}/{len(self.obstacles_data)}")
        stats = {
            "visited": len(visited),
            "total_obstacles": len(self.obstacles_data),
            "total_time": total_time,
        }

        # Quick sanity check: the simulator frames should stay within the arena bounds.
        if frames:
            min_x = min(p[0] for p in frames)
            max_x = max(p[0] for p in frames)
            min_y = min(p[1] for p in frames)
            max_y = max(p[1] for p in frames)
            if (
                min_x < GRID_MIN - 1e-6
                or max_x > GRID_MAX + 1e-6
                or min_y < GRID_MIN - 1e-6
                or max_y > GRID_MAX + 1e-6
            ):
                print(
                    "WARNING: animation frames exceed arena bounds:",
                    f"x=[{min_x:.3f},{max_x:.3f}]",
                    f"y=[{min_y:.3f},{max_y:.3f}]",
                )

        running = True
        frame_idx = 0
        
        # Animation loop
        while running:
            self.screen.fill(COLOR_BG)
            
            # Event Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r: # Reset animation
                        frame_idx = 0

            # Draw Static Elements
            self.draw_start_zone()
            self.draw_grid()
            self.draw_obstacles()
            
            # Draw Full Path Trace (disabled by default)
            if DRAW_PATH and len(frames) > 1:
                points = []
                for fx, fy, _ in frames:
                    sx, sy = self.to_screen_coords(fx, fy)
                    points.append((sx, sy))
                pygame.draw.lines(self.screen, COLOR_PATH, False, points, 2)

            # Draw Robot Animation (smooth frames)
            if frame_idx < len(frames):
                x, y, theta = frames[frame_idx]
                camera_x, camera_y = self.draw_camera_view_area(x, y, theta)

                if frame_idx in snap_events:
                    self.draw_snap_triangle(camera_x, camera_y, snap_events[frame_idx])

                center = self.draw_robot(x, y, theta)

                if frame_idx in snap_events:
                    snap_id = snap_events[frame_idx]
                    pygame.draw.circle(self.screen, COLOR_FLASH, center, ROBOT_HALF + 8, 3)
                    text_surface = self.snap_font.render(f"SNAP {snap_id}!", True, COLOR_SNAP_TEXT)
                    self.screen.blit(text_surface, (center[0] + 20, center[1] - 20))
                elif frame_idx in fin_events:
                    pygame.draw.circle(self.screen, COLOR_FLASH, center, ROBOT_HALF + 8, 3)
                    text_surface = self.snap_font.render("FIN", True, COLOR_SNAP_TEXT)
                    self.screen.blit(text_surface, (center[0] + 20, center[1] - 20))

                frame_idx += 1
                # After the last (FIN-hold) frame is displayed, auto-close the window.
                if AUTO_CLOSE_AFTER_FIN and frame_idx >= len(frames):
                    running = False
            else:
                # Draw robot at final position
                last_x, last_y, last_theta = frames[-1]
                self.draw_camera_view_area(last_x, last_y, last_theta)
                self.draw_robot(last_x, last_y, last_theta)
                if AUTO_CLOSE_AFTER_FIN:
                    running = False

            pygame.display.flip()
            self.clock.tick(FPS) # FPS

        pygame.quit()
        return stats

run_count = 0
sum_visited = 0
sum_total_obstacles = 0
sum_total_time = 0.0

while True:
    # Random map each run
    rng = random.Random()
    possible_total_num_obstacles = [5,6,7,8]
    total_num_obstacles = rng.choice(possible_total_num_obstacles)
    selected_map = get_random_map(num_obstacles=total_num_obstacles)

    # Robot Start Config (geometric centre, in grid units)
    start_x = 2
    start_y = 1.75
    start_dir = Orientation.UP

    sim = Simulator(selected_map, start_x, start_y, start_dir)
    stats = sim.start_simulation()

    run_count += 1
    sum_visited += stats["visited"]
    sum_total_obstacles += stats["total_obstacles"]
    sum_total_time += stats["total_time"]

    avg_visited = sum_visited / run_count
    avg_visit_rate = (sum_visited / sum_total_obstacles) if sum_total_obstacles else 0.0
    avg_total_time = sum_total_time / run_count
    print(f"Running avg visit rate: {avg_visit_rate:.3f}")
    print(f"Running avg total time: {avg_total_time:.2f}s")
