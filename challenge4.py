from challenge1 import CityGraph, CityLayoutCSP
from challenge2 import build_road_network, apply_road_network_to_graph
from challenge5 import predict_crime_risk, deploy_police
from challenge3 import place_ambulances
import random
import heapq
import time


MIN_EDGE_WEIGHT = 0.8


def manhattan_heuristic(graph, node, goal):
    r1, c1 = graph.node_coords(node)
    r2, c2 = graph.node_coords(goal)
    return MIN_EDGE_WEIGHT * (abs(r1 - r2) + abs(c1 - c2))


def astar(graph, start, goal):
    if start == goal:
        return [start], 0

    open_set = [(0 + manhattan_heuristic(graph, start, goal), 0, start)]
    g_score = {start: 0}
    came_from = {start: None}
    closed = set()

    while open_set:
        f, g, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path, g

        if current in closed:
            continue
        closed.add(current)

        for neighbor in graph.adj[current]:
            if neighbor in closed:
                continue
            if not graph.accessible[neighbor]:
                continue

            weight = graph.adj[current][neighbor]
            if weight == float("inf"):
                continue

            tentative_g = g + weight

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                h = manhattan_heuristic(graph, neighbor, goal)
                f_new = tentative_g + h
                came_from[neighbor] = current
                heapq.heappush(open_set, (f_new, tentative_g, neighbor))

    return None, float("inf")


def block_road(graph, u, v):
    if v in graph.adj[u]:
        graph.adj[u][v] = float("inf")
    if u in graph.adj[v]:
        graph.adj[v][u] = float("inf")
    graph._notify("road_blocked", {"u": u, "v": v})


def unblock_road(graph, u, v):
    base_u = 0.8 if graph.location_type[u] == "Residential" else 1.0
    base_v = 0.8 if graph.location_type[v] == "Residential" else 1.0
    base = min(base_u, base_v)
    cost_u = base * (1.0 + graph.risk_index[v])
    cost_v = base * (1.0 + graph.risk_index[u])
    graph.adj[u][v] = cost_u
    graph.adj[v][u] = cost_v
    graph._notify("road_unblocked", {"u": u, "v": v})


def is_road_blocked(graph, u, v):
    if v not in graph.adj[u]:
        return True
    return graph.adj[u][v] == float("inf")


class EmergencyRouter:
    def __init__(self, graph):
        self.graph = graph
        self.current_position = None
        self.targets = []
        self.current_target_idx = 0
        self.current_path = []
        self.current_path_idx = 0
        self.blocked_roads = []
        self.event_log = []
        self.completed = False
        self.total_cost = 0

    def set_mission(self, start, targets):
        self.current_position = start
        self.targets = list(targets)
        self.current_target_idx = 0
        self.current_path = []
        self.current_path_idx = 0
        self.completed = False
        self.total_cost = 0
        self.event_log = []

        r, c = self.graph.node_coords(start)
        self._log(f"Mission started at node {start} ({r},{c}) with {len(targets)} targets")

        self._plan_next_leg()

    def _log(self, message):
        entry = {"time": len(self.event_log), "message": message}
        self.event_log.append(entry)
        print(f"  [ROUTER] {message}")

    def _plan_next_leg(self):
        if self.current_target_idx >= len(self.targets):
            self.completed = True
            self._log("All targets reached. Mission complete!")
            return True

        target = self.targets[self.current_target_idx]
        path, cost = astar(self.graph, self.current_position, target)

        if path is None:
            r, c = self.graph.node_coords(target)
            self._log(f"NO PATH to target {target} ({r},{c})! Target unreachable.")
            self.current_target_idx += 1
            return self._plan_next_leg()

        self.current_path = path
        self.current_path_idx = 0

        r1, c1 = self.graph.node_coords(self.current_position)
        r2, c2 = self.graph.node_coords(target)
        self._log(f"Planned route: node {self.current_position} ({r1},{c1}) -> "
                  f"node {target} ({r2},{c2}), {len(path)} steps, cost={round(cost, 2)}")
        return True

    def _is_path_still_valid(self):
        if not self.current_path:
            return False
        for i in range(self.current_path_idx, len(self.current_path) - 1):
            u = self.current_path[i]
            v = self.current_path[i + 1]
            if is_road_blocked(self.graph, u, v):
                return False
        return True

    def on_road_blocked(self, u, v):
        block_road(self.graph, u, v)
        self.blocked_roads.append((u, v))

        r1, c1 = self.graph.node_coords(u)
        r2, c2 = self.graph.node_coords(v)
        self._log(f"Road blocked: {u} ({r1},{c1}) <-> {v} ({r2},{c2})")

        if self.completed or not self.current_path:
            return

        if not self._is_path_still_valid():
            self._log("Current path invalidated! Re-planning...")
            self._plan_next_leg()

    def step(self):
        if self.completed:
            return True

        if not self.current_path:
            self._plan_next_leg()
            if self.completed:
                return True

        if self.current_path_idx < len(self.current_path) - 1:
            next_node = self.current_path[self.current_path_idx + 1]
            if is_road_blocked(self.graph, self.current_position, next_node):
                self._log("Next road is blocked! Re-planning...")
                self._plan_next_leg()
                if self.completed:
                    return True
                return False

            edge_cost = self.graph.adj[self.current_position][next_node]
            self.total_cost += edge_cost
            self.current_position = next_node
            self.current_path_idx += 1

        if self.current_path_idx >= len(self.current_path) - 1:
            target = self.targets[self.current_target_idx]
            r, c = self.graph.node_coords(target)
            self._log(f"Reached target {target} ({r},{c})! "
                      f"(target {self.current_target_idx + 1}/{len(self.targets)})")
            self.current_target_idx += 1
            self._plan_next_leg()

        return self.completed

    def get_status(self):
        return {
            "position": self.current_position,
            "targets_remaining": len(self.targets) - self.current_target_idx,
            "targets_total": len(self.targets),
            "total_cost": round(self.total_cost, 2),
            "completed": self.completed,
            "blocked_roads": len(self.blocked_roads),
            "current_path": list(self.current_path),
        }


def generate_random_flood(graph, road_edges, n_floods=1):
    valid_edges = []
    for u, v, c in road_edges:
        if not is_road_blocked(graph, u, v):
            valid_edges.append((u, v))

    if not valid_edges:
        return []

    floods = []
    for _ in range(min(n_floods, len(valid_edges))):
        edge = random.choice(valid_edges)
        valid_edges.remove(edge)
        floods.append(edge)
    return floods


def pick_random_targets(graph, n_targets=3, exclude=None):
    candidates = []
    for node in range(graph.total_nodes):
        if not graph.accessible[node]:
            continue
        if graph.location_type[node] == "Residential":
            if exclude is not None and node == exclude:
                continue
            candidates.append(node)

    if len(candidates) < n_targets:
        return candidates
    return random.sample(candidates, n_targets)


def run_emergency_simulation(graph, road_edges, ambulance_positions, n_steps=20):
    print(f"\n[CH4] Starting emergency simulation ({n_steps} steps)")

    start = ambulance_positions[0]
    targets = pick_random_targets(graph, n_targets=4, exclude=start)

    print(f"[CH4] Ambulance starting from node {start} {graph.node_coords(start)}")
    print(f"[CH4] Targets to reach:")
    for i, t in enumerate(targets):
        print(f"  Target {i + 1}: node {t} {graph.node_coords(t)}")
    print()

    router = EmergencyRouter(graph)
    router.set_mission(start, targets)

    for step in range(n_steps):
        print(f"\n--- Simulation Step {step + 1}/{n_steps} ---")

        if step > 0 and step % 4 == 0 and random.random() < 0.7:
            floods = generate_random_flood(graph, road_edges, n_floods=1)
            for u, v in floods:
                router.on_road_blocked(u, v)

        for _ in range(3):
            done = router.step()
            if done:
                break

        status = router.get_status()
        r, c = graph.node_coords(status["position"])
        print(f"  Position: node {status['position']} ({r},{c})")
        print(f"  Targets remaining: {status['targets_remaining']}/{status['targets_total']}")
        print(f"  Total cost so far: {status['total_cost']}")

        if done:
            print(f"\n[CH4] Mission completed in step {step + 1}!")
            break

    if not router.completed:
        print(f"\n[CH4] Mission not completed within {n_steps} steps")

    print(f"\n[CH4] Final status:")
    status = router.get_status()
    print(f"  Total cost: {status['total_cost']}")
    print(f"  Roads blocked: {status['blocked_roads']}")
    print(f"  Completed: {status['completed']}")

    return router


if __name__ == "__main__":
    print("=" * 60)
    print("  CityMind - Challenge 4: Emergency Routing (A*)")
    print("=" * 60)

    graph = CityGraph(n=15)

    print("\n--- Running Challenge 1 (CSP) ---")
    csp = CityLayoutCSP(graph)
    csp.solve(use_min_counts=True)

    print("\n--- Running Challenge 2 (Roads) ---")
    road_edges = build_road_network(graph)
    if road_edges:
        apply_road_network_to_graph(graph, road_edges)

    print("\n--- Running Challenge 5 (Crime Risk) ---")
    predictions, tree, kmeans = predict_crime_risk(graph)
    deploy_police(graph, predictions)

    print("\n--- Running Challenge 3 (Ambulance Placement) ---")
    positions, ga = place_ambulances(graph)

    print("\n--- Running Challenge 4 (Emergency Routing) ---")
    router = run_emergency_simulation(graph, road_edges, positions, n_steps=20)

    print(f"\n{'=' * 60}")
    print(f"  Emergency routing complete")
    print(f"{'=' * 60}")
    print(f"  Event log entries: {len(router.event_log)}")