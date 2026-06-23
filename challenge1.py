"""
CityMind — Challenge 1: City Layout Planning
==============================================
Solves the city layout as a Constraint Satisfaction Problem (CSP).

Techniques used:
  - Backtracking Search with forward checking
  - AC-3 (Arc Consistency) for constraint propagation
  - MRV (Minimum Remaining Values) heuristic for variable ordering
  - Min-Conflicts local search as fallback for infeasible grids

Constraints:
  C1: Industrial zones cannot be adjacent to Schools or Hospitals.
  C2: Every Residential area must be within 3 road hops of at least one Hospital.
  C3: Power Plants must be within 2 road hops of at least one Industrial zone.
  C4: If no valid layout exists, identify the conflicting constraint and propose
      a minimum-conflict solution.

Authors: CityMind Group
"""

import random
import copy
import time
from collections import deque
from typing import Optional

# ─── Constants ────────────────────────────────────────────────────────────────

LOCATION_TYPES = [
    "Residential",
    "Hospital",
    "School",
    "Industrial",
    "PowerPlant",
    "AmbulanceDepot",
]

# Minimum counts to make the city meaningful
DEFAULT_MIN_COUNTS = {
    "Residential": 100,
    "Hospital": 9,
    "School": 5,
    "Industrial": 15,
    "PowerPlant": 4,
    "AmbulanceDepot": 3,
}


# ─── City Graph (Shared) ─────────────────────────────────────────────────────

class CityGraph:
    """
    Shared grid-based city graph. N×N grid with 4-connectivity.
    This is the single source of truth used by ALL modules.
    """

    def __init__(self, n: int = 15):
        self.n = n
        self.total_nodes = n * n

        # Node attributes  (indexed by node id = row * n + col)
        self.location_type: list[Optional[str]] = [None] * self.total_nodes
        self.population_density: list[int] = [0] * self.total_nodes
        self.risk_index: list[float] = [0.0] * self.total_nodes
        self.accessible: list[bool] = [True] * self.total_nodes
        # Cluster ID assigned by Challenge 5 K-Means (0,1,2 or -1 if not yet set)
        self.cluster_id: list[int] = [-1] * self.total_nodes

        # Edge data — adjacency list with weights
        # adj[u] = {v: weight, ...}
        self.adj: dict[int, dict[int, float]] = {i: {} for i in range(self.total_nodes)}
        self._build_grid_edges()

        # Observer pattern: listeners notified on any graph change
        self._listeners: list = []

    # ── grid helpers ──────────────────────────────────────────────────────

    def _build_grid_edges(self):
        """Create 4-connected grid edges with default cost 1.0."""
        for r in range(self.n):
            for c in range(self.n):
                u = r * self.n + c
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.n and 0 <= nc < self.n:
                        v = nr * self.n + nc
                        self.adj[u][v] = 1.0  # default cost

    def node_id(self, row: int, col: int) -> int:
        return row * self.n + col

    def node_coords(self, node_id: int) -> tuple[int, int]:
        return divmod(node_id, self.n)

    def neighbors(self, node_id: int) -> list[int]:
        """Return list of adjacent node IDs."""
        return list(self.adj[node_id].keys())

    def nodes_within_hops(self, source: int, max_hops: int) -> set[int]:
        """BFS to find all nodes within max_hops of source."""
        visited = {source}
        queue = deque([(source, 0)])
        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for nb in self.neighbors(node):
                if nb not in visited and self.accessible[nb]:
                    visited.add(nb)
                    queue.append((nb, depth + 1))
        return visited

    # ── observer pattern ──────────────────────────────────────────────────

    def register_listener(self, listener):
        self._listeners.append(listener)

    def _notify(self, event: str, data: dict):
        for listener in self._listeners:
            listener(event, data)

    def set_location_type(self, node_id: int, loc_type: str):
        self.location_type[node_id] = loc_type
        # Update edge weights: roads through Residential cost 0.8
        if loc_type == "Residential":
            for nb in self.neighbors(node_id):
                self.adj[nb][node_id] = 0.8
        self._notify("location_set", {"node": node_id, "type": loc_type})

    def update_edge_weights_with_risk(self):
        """Multiply edge weights by (1 + risk_index) of destination node."""
        for u in range(self.total_nodes):
            for v in self.adj[u]:
                base = 0.8 if self.location_type[v] == "Residential" else 1.0
                self.adj[u][v] = base * (1.0 + self.risk_index[v])
        self._notify("weights_updated", {})

    # ── display ───────────────────────────────────────────────────────────

    def print_grid(self):
        """Pretty-print the grid with single-char type codes."""
        codes = {
            "Residential": "R",
            "Hospital": "H",
            "School": "S",
            "Industrial": "I",
            "PowerPlant": "P",
            "AmbulanceDepot": "A",
            None: ".",
        }
        print(f"\n{'─' * (self.n * 4 + 1)}")
        for r in range(self.n):
            row_str = "│"
            for c in range(self.n):
                nid = self.node_id(r, c)
                code = codes.get(self.location_type[nid], "?")
                row_str += f" {code} │"
            print(row_str)
            print(f"{'─' * (self.n * 4 + 1)}")


# ─── CSP Solver ───────────────────────────────────────────────────────────────

class CityLayoutCSP:
    """
    Models the city layout as a CSP and solves it with:
      - AC-3 for arc consistency preprocessing
      - Backtracking with MRV heuristic and forward checking
      - Min-Conflicts fallback for infeasible instances
    """

    def __init__(self, graph: CityGraph, min_counts: dict = None):
        self.graph = graph
        self.n = graph.n
        self.total = graph.total_nodes
        self.min_counts = min_counts or DEFAULT_MIN_COUNTS

        # Variables: each node id
        self.variables = list(range(self.total))

        # Domains: initially all location types for each variable
        self.domains: dict[int, list[str]] = {
            v: list(LOCATION_TYPES) for v in self.variables
        }

        # Assignment: variable -> value
        self.assignment: dict[int, str] = {}

        # Track constraint violation counts for conflict analysis
        self.violation_counts = {"C1": 0, "C2": 0, "C3": 0}

    # ── Constraint checks ─────────────────────────────────────────────────

    def _check_c1_adjacency(self, node: int, val: str) -> bool:
        """C1: Industrial cannot be adjacent to School or Hospital."""
        if val == "Industrial":
            for nb in self.graph.neighbors(node):
                if nb in self.assignment and self.assignment[nb] in ("School", "Hospital"):
                    return False
        elif val in ("School", "Hospital"):
            for nb in self.graph.neighbors(node):
                if nb in self.assignment and self.assignment[nb] == "Industrial":
                    return False
        return True

    def _check_c2_hospital_access(self, node: int, val: str) -> bool:
        """
        C2: Every Residential area must be within 3 hops of a Hospital.
        We only fully validate this at the end (since hospitals may not be
        placed yet). During search, we do a soft check: if assigning
        Residential, at least one domain in the 3-hop neighborhood must
        still include Hospital.
        """
        if val != "Residential":
            return True
        # Check if any node within 3 hops is already a Hospital
        nearby = self.graph.nodes_within_hops(node, 3)
        for nb in nearby:
            if nb in self.assignment and self.assignment[nb] == "Hospital":
                return True
            if nb not in self.assignment and "Hospital" in self.domains.get(nb, []):
                return True  # potential future hospital
        return False

    def _check_c3_power_industrial(self, node: int, val: str) -> bool:
        """
        C3: Power Plants must be within 2 hops of at least one Industrial zone.
        Soft check during search (similar logic to C2).
        """
        if val != "PowerPlant":
            return True
        nearby = self.graph.nodes_within_hops(node, 2)
        for nb in nearby:
            if nb in self.assignment and self.assignment[nb] == "Industrial":
                return True
            if nb not in self.assignment and "Industrial" in self.domains.get(nb, []):
                return True
        return False

    def is_consistent(self, node: int, val: str) -> bool:
        """Check if assigning val to node is consistent with all constraints."""
        return (
            self._check_c1_adjacency(node, val)
            and self._check_c2_hospital_access(node, val)
            and self._check_c3_power_industrial(node, val)
        )

    # ── AC-3 Arc Consistency ──────────────────────────────────────────────

    def ac3(self) -> bool:
        """
        AC-3 algorithm: enforce arc consistency by iteratively removing
        domain values that cannot participate in any consistent assignment.
        Returns False if any domain becomes empty (no solution possible).
        """
        # Build queue of all arcs (directed pairs of constrained variables)
        queue = deque()
        for v in self.variables:
            for nb in self.graph.neighbors(v):
                queue.append((v, nb))

        while queue:
            xi, xj = queue.popleft()
            if self._revise(xi, xj):
                if len(self.domains[xi]) == 0:
                    return False  # domain wiped out — inconsistent
                for xk in self.graph.neighbors(xi):
                    if xk != xj:
                        queue.append((xk, xi))
        return True

    def _revise(self, xi: int, xj: int) -> bool:
        """Remove values from domain of xi that have no support in xj's domain."""
        revised = False
        to_remove = []
        for val_i in self.domains[xi]:
            # Check if there exists at least one val_j in domain[xj]
            # consistent with val_i at xi
            has_support = False
            for val_j in self.domains[xj]:
                if self._arc_consistent(xi, val_i, xj, val_j):
                    has_support = True
                    break
            if not has_support:
                to_remove.append(val_i)
                revised = True
        for val in to_remove:
            self.domains[xi].remove(val)
        return revised

    def _arc_consistent(self, xi: int, val_i: str, xj: int, val_j: str) -> bool:
        """Check if xi=val_i and xj=val_j can coexist (binary constraint)."""
        # C1: Industrial cannot be adjacent to School/Hospital
        if val_i == "Industrial" and val_j in ("School", "Hospital"):
            return False
        if val_j == "Industrial" and val_i in ("School", "Hospital"):
            return False
        return True

    # ── MRV Heuristic ─────────────────────────────────────────────────────

    def select_unassigned_variable(self) -> Optional[int]:
        """
        MRV: pick the unassigned variable with the fewest remaining
        legal values. Ties broken by degree (most constraints).
        """
        unassigned = [v for v in self.variables if v not in self.assignment]
        if not unassigned:
            return None
        return min(
            unassigned,
            key=lambda v: (len(self.domains[v]), -len(self.graph.neighbors(v))),
        )

    # ── Forward Checking ──────────────────────────────────────────────────

    def forward_check(self, node: int, val: str) -> Optional[dict]:
        """
        After assigning node=val, prune inconsistent values from
        neighbors' domains. Returns the pruned values (for undo)
        or None if any domain is emptied.
        """
        pruned: dict[int, list[str]] = {}
        for nb in self.graph.neighbors(node):
            if nb in self.assignment:
                continue
            pruned[nb] = []
            for nb_val in list(self.domains[nb]):
                if not self._arc_consistent(nb, nb_val, node, val):
                    self.domains[nb].remove(nb_val)
                    pruned[nb].append(nb_val)
            if len(self.domains[nb]) == 0:
                # Undo pruning
                for nb2, vals in pruned.items():
                    self.domains[nb2].extend(vals)
                return None
        return pruned

    # ── Backtracking Search ───────────────────────────────────────────────

    def solve(self, use_min_counts: bool = True) -> bool:
        """
        Main entry point. Runs AC-3, then backtracking search.
        If use_min_counts is True, enforces minimum type counts.
        Returns True if a valid layout was found.
        """
        print("[CSP] Running AC-3 preprocessing...")
        t0 = time.time()
        if not self.ac3():
            print("[CSP] AC-3 detected inconsistency — no solution possible.")
            return False
        print(f"[CSP] AC-3 completed in {time.time() - t0:.3f}s")

        print("[CSP] Starting backtracking search with MRV + forward checking...")
        t0 = time.time()

        if use_min_counts:
            # Strategy: pre-assign required minimum counts using a greedy
            # heuristic, then fill remaining cells with backtracking.
            success = self._assign_with_min_counts()
        else:
            success = self._backtrack(depth=0, max_depth=self.total)

        elapsed = time.time() - t0
        if success:
            print(f"[CSP] Solution found in {elapsed:.3f}s")
            self._apply_to_graph()
            return True
        else:
            print(f"[CSP] No solution via backtracking ({elapsed:.3f}s). "
                  f"Attempting min-conflicts fallback...")
            return False

    def _assign_with_min_counts(self) -> bool:
        """
        Two-phase assignment:
          Phase A — place required minimum counts of each type using
                    a randomized greedy approach that respects constraints.
          Phase B — fill remaining cells (mostly Residential) via backtracking.
        """
        # Shuffle placement order for non-Residential types first
        placement_order = []
        for loc_type in ["Hospital", "AmbulanceDepot", "Industrial", "PowerPlant", "School"]:
            count = self.min_counts.get(loc_type, 0)
            placement_order.extend([loc_type] * count)
        random.shuffle(placement_order)

        # Collect candidate nodes (prefer spread-out placement)
        available = list(self.variables)
        random.shuffle(available)

        for loc_type in placement_order:
            placed = False
            for node in available:
                if node in self.assignment:
                    continue
                if self.is_consistent(node, loc_type):
                    self.assignment[node] = loc_type
                    placed = True
                    break
            if not placed:
                # Could not place this type — track violation
                self.violation_counts["C1"] += 1
                # Force-place with least conflict
                for node in available:
                    if node not in self.assignment:
                        self.assignment[node] = loc_type
                        break

        # Fill remaining with Residential
        for node in self.variables:
            if node not in self.assignment:
                self.assignment[node] = "Residential"

        # Validate the full assignment
        if self._validate_full_assignment():
            return True

        # If invalid, try local repair
        return self._min_conflicts_repair(max_steps=5000)

    def _backtrack(self, depth: int, max_depth: int) -> bool:
        """Pure backtracking with MRV and forward checking."""
        if depth >= max_depth or len(self.assignment) == self.total:
            return self._validate_full_assignment()

        var = self.select_unassigned_variable()
        if var is None:
            return self._validate_full_assignment()

        for val in list(self.domains[var]):
            if self.is_consistent(var, val):
                self.assignment[var] = val
                pruned = self.forward_check(var, val)
                if pruned is not None:
                    if self._backtrack(depth + 1, max_depth):
                        return True
                    # Undo forward checking
                    for nb, vals in pruned.items():
                        self.domains[nb].extend(vals)
                del self.assignment[var]

        return False

    # ── Full Validation ───────────────────────────────────────────────────

    def _validate_full_assignment(self) -> bool:
        """Validate all constraints on the complete assignment."""
        if len(self.assignment) < self.total:
            return False

        # C1: Industrial not adjacent to School/Hospital
        for node in self.variables:
            if self.assignment[node] == "Industrial":
                for nb in self.graph.neighbors(node):
                    if self.assignment[nb] in ("School", "Hospital"):
                        return False

        # C2: Every Residential within 3 hops of a Hospital
        hospitals = {v for v, t in self.assignment.items() if t == "Hospital"}
        for node in self.variables:
            if self.assignment[node] == "Residential":
                nearby = self.graph.nodes_within_hops(node, 3)
                if not nearby.intersection(hospitals):
                    return False

        # C3: Every PowerPlant within 2 hops of an Industrial zone
        industrials = {v for v, t in self.assignment.items() if t == "Industrial"}
        for node in self.variables:
            if self.assignment[node] == "PowerPlant":
                nearby = self.graph.nodes_within_hops(node, 2)
                if not nearby.intersection(industrials):
                    return False

        return True

    # ── Min-Conflicts Fallback ────────────────────────────────────────────

    def _min_conflicts_repair(self, max_steps: int = 5000) -> bool:
        """
        Min-Conflicts local search: starts from the current (possibly
        invalid) assignment and iteratively changes values to reduce
        total constraint violations.
        """
        print("[CSP] Running min-conflicts local repair...")
        for step in range(max_steps):
            conflicts = self._find_conflicting_nodes()
            if not conflicts:
                print(f"[CSP] Min-conflicts converged at step {step}")
                return True

            # Pick a random conflicting node
            node = random.choice(conflicts)
            # Try each value, pick the one with fewest conflicts
            best_val = self.assignment[node]
            best_count = self._count_conflicts(node, best_val)
            for val in LOCATION_TYPES:
                c = self._count_conflicts(node, val)
                if c < best_count:
                    best_count = c
                    best_val = val
            self.assignment[node] = best_val

        remaining = len(self._find_conflicting_nodes())
        print(f"[CSP] Min-conflicts stopped after {max_steps} steps. "
              f"Remaining conflicts: {remaining}")
        return remaining == 0

    def _find_conflicting_nodes(self) -> list[int]:
        """Return list of nodes that participate in at least one constraint violation."""
        conflicting = set()

        # C1 violations
        for node in self.variables:
            if self.assignment.get(node) == "Industrial":
                for nb in self.graph.neighbors(node):
                    if self.assignment.get(nb) in ("School", "Hospital"):
                        conflicting.add(node)
                        conflicting.add(nb)

        # C2 violations
        hospitals = {v for v, t in self.assignment.items() if t == "Hospital"}
        for node in self.variables:
            if self.assignment.get(node) == "Residential":
                nearby = self.graph.nodes_within_hops(node, 3)
                if not nearby.intersection(hospitals):
                    conflicting.add(node)

        # C3 violations
        industrials = {v for v, t in self.assignment.items() if t == "Industrial"}
        for node in self.variables:
            if self.assignment.get(node) == "PowerPlant":
                nearby = self.graph.nodes_within_hops(node, 2)
                if not nearby.intersection(industrials):
                    conflicting.add(node)

        return list(conflicting)

    def _count_conflicts(self, node: int, val: str) -> int:
        """Count how many constraints are violated if node is set to val."""
        old = self.assignment.get(node)
        self.assignment[node] = val
        count = 0

        # C1
        if val == "Industrial":
            for nb in self.graph.neighbors(node):
                if self.assignment.get(nb) in ("School", "Hospital"):
                    count += 1
        elif val in ("School", "Hospital"):
            for nb in self.graph.neighbors(node):
                if self.assignment.get(nb) == "Industrial":
                    count += 1

        # C2
        if val == "Residential":
            hospitals = {v for v, t in self.assignment.items() if t == "Hospital"}
            nearby = self.graph.nodes_within_hops(node, 3)
            if not nearby.intersection(hospitals):
                count += 1

        # C3
        if val == "PowerPlant":
            industrials = {v for v, t in self.assignment.items() if t == "Industrial"}
            nearby = self.graph.nodes_within_hops(node, 2)
            if not nearby.intersection(industrials):
                count += 1

        # Also check if neighbors are now in conflict because of this change
        for nb in self.graph.neighbors(node):
            nb_val = self.assignment.get(nb)
            if nb_val == "Industrial" and val in ("School", "Hospital"):
                count += 1
            if val == "Industrial" and nb_val in ("School", "Hospital"):
                pass  # already counted above

        if old is not None:
            self.assignment[node] = old
        else:
            del self.assignment[node]
        return count

    # ── Apply solution to shared graph ────────────────────────────────────

    def _apply_to_graph(self):
        """Write the solved assignment into the shared CityGraph."""
        for node, loc_type in self.assignment.items():
            self.graph.set_location_type(node, loc_type)
            # Assign population density based on type
            if loc_type == "Residential":
                self.graph.population_density[node] = random.randint(50, 100)
            elif loc_type in ("Hospital", "School"):
                self.graph.population_density[node] = random.randint(20, 60)
            elif loc_type == "Industrial":
                self.graph.population_density[node] = random.randint(10, 40)
            else:
                self.graph.population_density[node] = random.randint(5, 15)

    # ── Conflict Analysis Report ──────────────────────────────────────────

    def analyze_conflicts(self) -> dict:
        """
        If no valid layout was found, analyze which constraint caused
        the most violations and report it.
        """
        conflicts = {"C1": 0, "C2": 0, "C3": 0}

        for node in self.variables:
            val = self.assignment.get(node)
            if val is None:
                continue
            # C1
            if val == "Industrial":
                for nb in self.graph.neighbors(node):
                    if self.assignment.get(nb) in ("School", "Hospital"):
                        conflicts["C1"] += 1
            # C2
            if val == "Residential":
                hospitals = {v for v, t in self.assignment.items() if t == "Hospital"}
                nearby = self.graph.nodes_within_hops(node, 3)
                if not nearby.intersection(hospitals):
                    conflicts["C2"] += 1
            # C3
            if val == "PowerPlant":
                industrials = {v for v, t in self.assignment.items() if t == "Industrial"}
                nearby = self.graph.nodes_within_hops(node, 2)
                if not nearby.intersection(industrials):
                    conflicts["C3"] += 1

        worst = max(conflicts, key=conflicts.get)
        labels = {
            "C1": "Industrial zones adjacent to Schools/Hospitals",
            "C2": "Residential areas too far from Hospitals (>3 hops)",
            "C3": "Power Plants too far from Industrial zones (>2 hops)",
        }

        return {
            "violations": conflicts,
            "worst_constraint": worst,
            "description": labels[worst],
            "total_violations": sum(conflicts.values()),
        }

    # ── Statistics ────────────────────────────────────────────────────────

    def get_layout_stats(self) -> dict:
        """Return a summary of the solved layout."""
        counts = {t: 0 for t in LOCATION_TYPES}
        for val in self.assignment.values():
            counts[val] += 1
        return {
            "grid_size": f"{self.n}x{self.n}",
            "total_nodes": self.total,
            "type_counts": counts,
            "is_valid": self._validate_full_assignment(),
        }


# ─── Main: Demo / Test ───────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  CityMind — Challenge 1: City Layout Planning (CSP)")
    print("=" * 60)

    # Create the shared city graph
    N = 15
    graph = CityGraph(n=N)
    print(f"\n[INIT] Created {N}x{N} city grid ({graph.total_nodes} nodes)")

    # Create and solve the CSP
    csp = CityLayoutCSP(graph)
    success = csp.solve(use_min_counts=True)

    if success:
        stats = csp.get_layout_stats()
        print(f"\n[RESULT] Valid layout found!")
        print(f"  Grid size : {stats['grid_size']}")
        print(f"  Counts    :")
        for t, c in stats["type_counts"].items():
            print(f"    {t:16s}: {c}")
        print(f"  Valid     : {stats['is_valid']}")
    else:
        report = csp.analyze_conflicts()
        print(f"\n[RESULT] No fully valid layout. Conflict report:")
        print(f"  Violations        : {report['violations']}")
        print(f"  Worst constraint  : {report['worst_constraint']}")
        print(f"  Description       : {report['description']}")
        print(f"  Total violations  : {report['total_violations']}")

    # Print the grid
    graph.print_grid()

    # Quick constraint verification
    print("\n[VERIFY] Running constraint checks on final layout...")
    v_c1 = v_c2 = v_c3 = 0
    hospitals = {i for i in range(graph.total_nodes) if graph.location_type[i] == "Hospital"}
    industrials = {i for i in range(graph.total_nodes) if graph.location_type[i] == "Industrial"}

    for node in range(graph.total_nodes):
        lt = graph.location_type[node]
        if lt == "Industrial":
            for nb in graph.neighbors(node):
                if graph.location_type[nb] in ("School", "Hospital"):
                    v_c1 += 1
        if lt == "Residential":
            nearby = graph.nodes_within_hops(node, 3)
            if not nearby.intersection(hospitals):
                v_c2 += 1
        if lt == "PowerPlant":
            nearby = graph.nodes_within_hops(node, 2)
            if not nearby.intersection(industrials):
                v_c3 += 1

    print(f"  C1 violations (Industrial adj School/Hospital): {v_c1}")
    print(f"  C2 violations (Residential >3 hops from Hospital): {v_c2}")
    print(f"  C3 violations (PowerPlant >2 hops from Industrial): {v_c3}")

    if v_c1 == 0 and v_c2 == 0 and v_c3 == 0:
        print("   All constraints satisfied!")
    else:
        print("   Some constraints violated (min-conflict solution)")

    return graph  # Return for use by other modules


if __name__ == "__main__":
    main()