from challenge1 import CityGraph, CityLayoutCSP
from challenge2 import (build_road_network, apply_road_network_to_graph,
                         get_road_network_stats, find_all_nodes_by_type)
from challenge3 import (place_ambulances, evaluate_placement,
                         get_ambulance_coverage, AmbulancePlacementGA)
from challenge4 import (EmergencyRouter, generate_random_flood,
                         pick_random_targets, block_road, astar)
from challenge5 import (predict_crime_risk, deploy_police, get_risk_stats)
import random
import time


class CityMindSimulation:
    def __init__(self, grid_size=15, seed=None):
        if seed is not None:
            random.seed(seed)
        self.grid_size = grid_size
        self.graph = None
        self.road_edges = None
        self.road_set = None
        self.predictions = None
        self.police_nodes = None
        self.ambulance_positions = None
        self.router = None
        self.event_log = []
        self.step_count = 0
        self.initialized = False

    def log(self, message):
        entry = {
            "step": self.step_count,
            "time": time.time(),
            "message": message,
        }
        self.event_log.append(entry)
        print(f"  [SIM Step {self.step_count}] {message}")

    def initialize(self):
        print("=" * 60)
        print("  CityMind — Full System Initialization")
        print("=" * 60)

        print("\n[STEP 0a] Challenge 1: City Layout Planning (CSP)")
        print("-" * 50)
        self.graph = CityGraph(n=self.grid_size)
        csp = CityLayoutCSP(self.graph)
        success = csp.solve(use_min_counts=True)
        if success:
            stats = csp.get_layout_stats()
            self.log(f"Layout generated: {stats['type_counts']}")
        else:
            report = csp.analyze_conflicts()
            self.log(f"Layout has conflicts: {report['violations']}")
        self.graph.print_grid()

        print(f"\n[STEP 0b] Challenge 2: Road Network Optimization (Kruskal's)")
        print("-" * 50)
        self.road_edges = build_road_network(self.graph)
        if self.road_edges:
            self.road_set = apply_road_network_to_graph(self.graph, self.road_edges)
            road_stats = get_road_network_stats(self.graph, self.road_edges)
            self.log(f"Road network built: {road_stats['total_edges']} edges, "
                     f"cost={road_stats['total_cost']}")

        print(f"\n[STEP 0c] Challenge 5: Crime Risk Prediction (K-Means + Decision Tree)")
        print("-" * 50)
        self.predictions, self.tree, self.kmeans = predict_crime_risk(self.graph)
        self.police_nodes = deploy_police(self.graph, self.predictions)
        risk_stats = get_risk_stats(self.graph, self.predictions)
        self.log(f"Risk prediction complete: {risk_stats}")

        print(f"\n[STEP 0d] Challenge 3: Initial Ambulance Placement (GA)")
        print("-" * 50)
        self.ambulance_positions, self.ga = place_ambulances(self.graph)
        max_resp, avg_resp = evaluate_placement(self.graph, self.ambulance_positions)
        self.log(f"Ambulances placed at {self.ambulance_positions}, "
                 f"max_response={round(max_resp, 2)}")

        self.initialized = True
        print(f"\n{'=' * 60}")
        print(f"  Initialization complete. Ready for simulation.")
        print(f"{'=' * 60}")

    def run_simulation(self, n_steps=20, flood_chance=0.4, flood_interval=3):
        if not self.initialized:
            self.initialize()

        print(f"\n{'=' * 60}")
        print(f"  CityMind — 20-Step Simulation")
        print(f"{'=' * 60}")

        start_node = self.ambulance_positions[0]
        targets = pick_random_targets(self.graph, n_targets=3, exclude=start_node)

        print(f"\nEmergency mission:")
        print(f"  Start: node {start_node} {self.graph.node_coords(start_node)}")
        print(f"  Targets ({len(targets)}):")
        for i, t in enumerate(targets):
            r, c = self.graph.node_coords(t)
            print(f"    {i + 1}. node {t} ({r},{c}) risk={self.graph.risk_index[t]}")

        self.router = EmergencyRouter(self.graph)
        self.router.set_mission(start_node, targets)

        reeval_threshold = 2.0
        last_max_response = evaluate_placement(self.graph, self.ambulance_positions)[0]

        for step in range(1, n_steps + 1):
            self.step_count = step
            print(f"\n{'─' * 40}")
            print(f"  SIMULATION STEP {step}/{n_steps}")
            print(f"{'─' * 40}")

            if step % flood_interval == 0 and random.random() < flood_chance:
                floods = generate_random_flood(self.graph, self.road_edges, n_floods=1)
                for u, v in floods:
                    self.router.on_road_blocked(u, v)
                    self.log(f"FLOOD: road {u}<->{v} blocked")

            for _ in range(5):   # 5 moves per step -> 100 total over 20 steps
                done = self.router.step()
                if done:
                    break

            if step % 5 == 0 and not self.router.completed:
                new_max, new_avg = evaluate_placement(self.graph, self.ambulance_positions)
                if abs(new_max - last_max_response) > reeval_threshold:
                    self.log(f"Risk shift detected (was {round(last_max_response, 2)}, "
                             f"now {round(new_max, 2)}). Re-running ambulance GA...")
                    self.ambulance_positions, self.ga = place_ambulances(self.graph)
                    last_max_response = new_max
                    self.log(f"Ambulances repositioned to {self.ambulance_positions}")

            status = self.router.get_status()
            pos = status["position"]
            r, c = self.graph.node_coords(pos)
            print(f"  Position: node {pos} ({r},{c})")
            print(f"  Targets remaining: {status['targets_remaining']}/{status['targets_total']}")
            print(f"  Travel cost: {status['total_cost']}")
            print(f"  Roads blocked: {status['blocked_roads']}")

            if done:
                self.log(f"Mission COMPLETE at step {step}, total cost={status['total_cost']}")
                break

        if not self.router.completed:
            self.log(f"Mission incomplete after {n_steps} steps")

        self._print_summary()

    def _print_summary(self):
        print(f"\n{'=' * 60}")
        print(f"  SIMULATION SUMMARY")
        print(f"{'=' * 60}")

        status = self.router.get_status()
        print(f"  Mission completed  : {status['completed']}")
        print(f"  Total travel cost  : {status['total_cost']}")
        print(f"  Roads blocked      : {status['blocked_roads']}")
        print(f"  Targets reached    : {status['targets_total'] - status['targets_remaining']}"
              f"/{status['targets_total']}")

        risk_stats = get_risk_stats(self.graph, self.predictions)
        print(f"\n  Risk zones         : {risk_stats}")
        print(f"  Police deployed    : {len(self.police_nodes)} officers")
        print(f"  Ambulance positions: {self.ambulance_positions}")

        max_resp, avg_resp = evaluate_placement(self.graph, self.ambulance_positions)
        print(f"  Max response dist  : {round(max_resp, 2)}")
        print(f"  Avg response dist  : {round(avg_resp, 2)}")

        print(f"\n  Event log ({len(self.event_log)} entries):")
        for entry in self.event_log:
            print(f"    Step {entry['step']}: {entry['message']}")

    def get_state(self):
        return {
            "graph": self.graph,
            "road_edges": self.road_edges,
            "road_set": self.road_set,
            "predictions": self.predictions,
            "police_nodes": self.police_nodes,
            "ambulance_positions": self.ambulance_positions,
            "router": self.router,
            "event_log": self.event_log,
            "step_count": self.step_count,
        }


if __name__ == "__main__":
    sim = CityMindSimulation(grid_size=15, seed=42)
    sim.initialize()
    sim.run_simulation(n_steps=20)