from __future__ import annotations

import json
import traceback
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from algorithm import AStarPlanner, Node, Obstacle, plan_overall_path


app = Flask(__name__)
CORS(app)


def _node_to_dict(node: Node) -> Dict[str, Any]:
    return {
        "x": float(node.x),
        "y": float(node.y),
        "h": int(node.t),
    }


def _obstacle_to_dict(obstacle: Obstacle, obstacle_id: Optional[int] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "x": float(obstacle.x),
        "y": float(obstacle.y),
        "h": int(obstacle.h),
    }
    if obstacle_id is not None:
        out["id"] = int(obstacle_id)
    return out


def _serialize_plan_result(
    result: Dict[str, Any],
    obstacle_id_by_obstacle: Dict[Obstacle, int],
) -> Dict[str, Any]:

    chosen_views_by_obstacle = []
    for ob, view in result["chosen_views_by_obstacle"]:
        chosen_views_by_obstacle.append(
            {
                "obstacle": _obstacle_to_dict(ob, obstacle_id_by_obstacle.get(ob)),
                "view": _node_to_dict(view),
            }
        )

    serialized = {
        "chosen_views_by_obstacle": chosen_views_by_obstacle,
        "full_path_nodes": [_node_to_dict(node) for node in result["full_path_nodes"]],
        "full_actions": list(result["full_actions"]),
        "travel_cost": float(result["travel_cost"]),
        "total_cost": float(result["total_cost"]),
    }
    return serialized


def _parse_request_payload(payload: Any) -> tuple[List[Obstacle], Dict[Obstacle, int], Node]:
    if not isinstance(payload, dict):
        raise ValueError("Request JSON must be an object.")

    obstacles_raw = payload.get("obstacles")
    robot_raw = payload.get("robot")

    if not isinstance(obstacles_raw, list):
        raise ValueError("'obstacles' must be a list.")
    if not isinstance(robot_raw, dict):
        raise ValueError("'robot' must be an object.")

    obstacles: List[Obstacle] = []
    obstacle_id_by_obstacle: Dict[Obstacle, int] = {}
    for idx, item in enumerate(obstacles_raw):
        if not isinstance(item, dict):
            raise ValueError(f"'obstacles[{idx}]' must be an object.")
        if not {"id", "x", "y", "h"}.issubset(item):
            raise ValueError(f"'obstacles[{idx}]' must contain keys: id, x, y, h.")

        obstacle = Obstacle(float(item["x"]), float(item["y"]), int(item["h"]))
        obstacle_id = int(item["id"])
        obstacles.append(obstacle)
        obstacle_id_by_obstacle[obstacle] = obstacle_id

    if not {"x", "y", "h"}.issubset(robot_raw):
        raise ValueError("'robot' must contain keys: x, y, h.")

    start = Node(float(robot_raw["x"]), float(robot_raw["y"]), int(robot_raw["h"]))
    return obstacles, obstacle_id_by_obstacle, start


@app.route("/path", methods=["POST"])
def path_finding():
    payload = request.get_json(silent=True)
    print("Received request JSON:")
    print(json.dumps(payload, indent=2))

    try:
        obstacles, obstacle_id_by_obstacle, start = _parse_request_payload(payload)
    except (TypeError, ValueError) as exc:
        response = {"data": None, "error": str(exc)}
        print("Sending response JSON:")
        print(json.dumps(response, indent=2))
        return jsonify(response), 400

    try:
        planner = AStarPlanner()
        planner.set_obstacles(obstacles)
        result = plan_overall_path(start, planner)
    except Exception as exc:
        response = {"data": None, "error": f"Internal planner error: {exc}"}
        print("Backend exception while planning:")
        traceback.print_exc()
        print("Sending response JSON:")
        print(json.dumps(response, indent=2))
        return jsonify(response), 500

    if result is None:
        response = {"data": None, "error": "No feasible path found."}
        print("Sending response JSON:")
        print(json.dumps(response, indent=2))
        return jsonify(response), 400

    serialized = _serialize_plan_result(result, obstacle_id_by_obstacle)
    response = {"data": serialized, "error": None}
    print("Sending response JSON:")
    print(json.dumps(response, indent=2))
    return jsonify(response), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)
