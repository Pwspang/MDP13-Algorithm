from __future__ import annotations

import random
from consts import Orientation, CENTER_VIEWS, OFF_CENTER_VIEWS, OFF_CENTER_SHIFTS, STEP
from algorithm import Obstacle, get_viewing_nodes

def get_sample_maps():
    """
    Returns a list of obstacle configurations.
    Each configuration is a list of dictionaries compatible with MyAlgorithm/algorithm.py.
    Coordinates are 0-19 (for 20x20 grid).
    Direction encoding (Orientation): 0=E, 1=N, 2=W, 3=S.
    """
    maps = []

    # Map 1: Simple Scatter
    maps.append([
        {'x': 15.5, 'y': 19.5, 'd': Orientation.DOWN, 'id': 0},
        {'x': 2.5, 'y': 17.5, 'd': Orientation.DOWN, 'id': 1},
        {'x': 9.5, 'y': 16.5, 'd': Orientation.RIGHT, 'id': 2},
        {'x': 5.5, 'y': 11.5, 'd': Orientation.UP, 'id': 3},
        {'x': 12.5, 'y': 10.5, 'd': Orientation.LEFT, 'id': 4},
        {'x': 19.5, 'y': 8.5, 'd': Orientation.LEFT, 'id': 5},
        {'x': 7.5, 'y': 5.5, 'd': Orientation.UP, 'id': 6},
        {'x': 14.5, 'y': 2.5, 'd': Orientation.RIGHT, 'id': 7}
    ])
    
    maps.append([
    {'x': 10, 'y': 15, 'd': Orientation.UP, 'id': 0},
    {'x': 4, 'y': 15, 'd': Orientation.LEFT, 'id': 1},
    {'x': 7, 'y': 5, 'd': Orientation.LEFT, 'id': 2},
    {'x': 9, 'y': 8, 'd': Orientation.DOWN, 'id': 3},
    {'x': 16, 'y': 10, 'd': Orientation.LEFT, 'id': 4}
    ])

    # Map 2: The "Far Corners" (Long distance travel)
    # Tests if the robot can efficiently travel across the entire 20x20 grid.
    maps.append([
        {'x': 18, 'y': 18, 'd': Orientation.DOWN, 'id': 0},
        {'x': 18, 'y': 1, 'd': Orientation.LEFT, 'id': 1},
        {'x': 2, 'y': 18, 'd': Orientation.RIGHT, 'id': 2},
        {'x': 10, 'y': 10, 'd': Orientation.UP, 'id': 3},
        {'x': 15, 'y': 10, 'd': Orientation.DOWN, 'id': 4}
    ])
    

    # Map 3: Cluttered Center
    maps.append([
        {'x': 8, 'y': 10, 'd': Orientation.UP, 'id': 0},
        {'x': 9, 'y': 12, 'd': Orientation.RIGHT, 'id': 1},
        {'x': 11, 'y': 10, 'd': Orientation.DOWN, 'id': 2},
        {'x': 10, 'y': 8, 'd': Orientation.LEFT, 'id': 3},
        {'x': 5, 'y': 5, 'd': Orientation.UP, 'id': 4},
        {'x': 15, 'y': 15, 'd': Orientation.DOWN, 'id': 5}
    ])

    # Map 4: Vertical Lines
    maps.append([
        {'x': 5, 'y': 5, 'd': Orientation.RIGHT, 'id': 0},
        {'x': 5, 'y': 10, 'd': Orientation.RIGHT, 'id': 1},
        {'x': 5, 'y': 15, 'd': Orientation.RIGHT, 'id': 2},
        {'x': 15, 'y': 5, 'd': Orientation.LEFT, 'id': 3},
        {'x': 15, 'y': 10, 'd': Orientation.LEFT, 'id': 4},
        {'x': 15, 'y': 15, 'd': Orientation.LEFT, 'id': 5}
    ])

    # Map 5: Hard Navigation (Zig Zag)
    maps.append([
        {'x': 3, 'y': 3, 'd': Orientation.UP, 'id': 0},
        {'x': 8, 'y': 16, 'd': Orientation.DOWN, 'id': 1},
        {'x': 12, 'y': 4, 'd': Orientation.UP, 'id': 2},
        {'x': 17, 'y': 17, 'd': Orientation.LEFT, 'id': 3},
        {'x': 10, 'y': 10, 'd': Orientation.RIGHT, 'id': 4}
    ])
    
    # Map 6: The "Slalom" (Weaving back and forth)
    # Forces the robot to zig-zag across the board.
    maps.append([
        {'x': 5, 'y': 5, 'd': Orientation.RIGHT, 'id': 0},
        {'x': 10, 'y': 10, 'd': Orientation.LEFT, 'id': 1},
        {'x': 15, 'y': 5, 'd': Orientation.RIGHT, 'id': 2},
        {'x': 10, 'y': 15, 'd': Orientation.LEFT, 'id': 3},
        {'x': 5, 'y': 15, 'd': Orientation.UP, 'id': 4}
    ])

    # Map 7: Corners and Edges
    maps.append([
        {'x': 2, 'y': 18, 'd': Orientation.DOWN, 'id': 0},
        {'x': 18, 'y': 18, 'd': Orientation.LEFT, 'id': 1},
        {'x': 18, 'y': 2, 'd': Orientation.UP, 'id': 2},
        {'x': 2, 'y': 2, 'd': Orientation.RIGHT, 'id': 3},
        {'x': 10, 'y': 10, 'd': Orientation.UP, 'id': 4}
    ])


    # Map 8: The "Trap" (Cluster in the middle)
    # A tight cluster that forces the robot to navigate carefully without hitting others.
    maps.append([
        {'x': 8, 'y': 8, 'd': Orientation.UP, 'id': 0},
        {'x': 12, 'y': 8, 'd': Orientation.UP, 'id': 1},
        {'x': 8, 'y': 12, 'd': Orientation.DOWN, 'id': 2},
        {'x': 12, 'y': 12, 'd': Orientation.DOWN, 'id': 3},
        {'x': 18, 'y': 18, 'd': Orientation.LEFT, 'id': 4}
    ])

    return maps


def get_random_map(
    num_obstacles: int = 5,
    *,
    seed: int | None = None,
    min_coord: int = 4,
    max_coord: int = 16,
):
    """
    Generate a random obstacle list for simulation.
    - Coordinates are in STEP increments within [min_coord, max_coord], inclusive.
    - Directions use Orientation (0=E,1=N,2=W,3=S).
    - Obstacle IDs are 0..num_obstacles-1.
    """
    rng = random.Random(seed)
    steps = int(round((max_coord - min_coord) / STEP))
    grid_values = [round(min_coord + STEP * i, 2) for i in range(steps + 1)]

    coords = set()
    obstacles = []

    max_attempts = 2000
    attempts = 0
    while len(obstacles) < num_obstacles and attempts < max_attempts:
        attempts += 1
        x = rng.choice(grid_values)
        y = rng.choice(grid_values)
        if (x, y) in coords:
            continue
        d = rng.choice([Orientation.RIGHT, Orientation.UP, Orientation.LEFT, Orientation.DOWN])

        # Tentatively add the obstacle and validate that every obstacle
        # in the current list still has at least one viewing node.
        candidate = {'x': x, 'y': y, 'd': d, 'id': len(obstacles)}
        temp_obstacles = obstacles + [candidate]
        obs_list = [Obstacle(o['x'], o['y'], int(o['d'])) for o in temp_obstacles]

        ok = True
        for ob in obs_list:
            views = get_viewing_nodes(
                ob,
                obs_list,
                center_ks=CENTER_VIEWS,
                off_ks=OFF_CENTER_VIEWS,
                off_shifts=OFF_CENTER_SHIFTS,
            )
            if len(views) == 0:
                ok = False
                break

        if not ok:
            continue

        # Accept candidate
        obstacles.append(candidate)
        coords.add((x, y))

    if len(obstacles) < num_obstacles:
        raise RuntimeError("Failed to generate random map with at least 1 viewing node per obstacle.")

    return obstacles
