from challenge1 import CityGraph, CityLayoutCSP
from challenge2 import build_road_network, apply_road_network_to_graph
from challenge5 import predict_crime_risk, deploy_police
import random
import heapq


def dijkstra(graph, source):
    dist = [float("inf")] * graph.total_nodes
    dist[source] = 0
    visited = [False] * graph.total_nodes
    heap = [(0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True
        for v in graph.adj[u]:
            if not graph.accessible[v]:
                continue
            weight = graph.adj[u][v]
            if weight == float("inf"):
                continue
            new_dist = d + weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                heapq.heappush(heap, (new_dist, v))

    return dist


def evaluate_placement(graph, ambulance_positions):
    all_dists = []
    for amb in ambulance_positions:
        all_dists.append(dijkstra(graph, amb))

    max_response = 0
    total_response = 0
    count = 0

    for node in range(graph.total_nodes):
        if not graph.accessible[node]:
            continue
        best_dist = float("inf")
        for i in range(len(ambulance_positions)):
            if all_dists[i][node] < best_dist:
                best_dist = all_dists[i][node]
        if best_dist == float("inf"):
            continue
        if best_dist > max_response:
            max_response = best_dist
        total_response += best_dist
        count += 1

    avg_response = total_response / count if count > 0 else 0
    return max_response, avg_response


class AmbulancePlacementGA:
    def __init__(self, graph, n_ambulances=3, pop_size=50, generations=100,
                 mutation_rate=0.1, tournament_size=3, elitism_rate=0.05):
        self.graph = graph
        self.n_ambulances = n_ambulances
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism_count = max(1, int(pop_size * elitism_rate))

        self.valid_nodes = []
        for node in range(graph.total_nodes):
            if graph.accessible[node]:
                self.valid_nodes.append(node)

        self.population = []
        self.fitness_cache = {}
        self.best_solution = None
        self.best_fitness = float("inf")
        self.generation_log = []

    def _random_chromosome(self):
        return random.sample(self.valid_nodes, self.n_ambulances)

    def _fitness(self, chromosome):
        key = tuple(sorted(chromosome))
        if key in self.fitness_cache:
            return self.fitness_cache[key]

        max_resp, avg_resp = evaluate_placement(self.graph, chromosome)
        self.fitness_cache[key] = max_resp
        return max_resp

    def _tournament_select(self):
        candidates = random.sample(range(len(self.population)), self.tournament_size)
        best = candidates[0]
        best_fit = self._fitness(self.population[best])
        for c in candidates[1:]:
            f = self._fitness(self.population[c])
            if f < best_fit:
                best_fit = f
                best = c
        return self.population[best]

    def _crossover(self, parent1, parent2):
        child = []
        for i in range(self.n_ambulances):
            if random.random() < 0.5:
                child.append(parent1[i])
            else:
                child.append(parent2[i])

        seen = set()
        for i in range(len(child)):
            if child[i] in seen:
                replacement = random.choice(self.valid_nodes)
                while replacement in seen:
                    replacement = random.choice(self.valid_nodes)
                child[i] = replacement
            seen.add(child[i])

        return child

    def _mutate(self, chromosome):
        mutated = list(chromosome)
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                new_node = random.choice(self.valid_nodes)
                while new_node in mutated:
                    new_node = random.choice(self.valid_nodes)
                mutated[i] = new_node
        return mutated

    def run(self):
        print(f"[CH3] Starting GA: pop={self.pop_size}, gen={self.generations}, "
              f"ambulances={self.n_ambulances}")

        self.population = []
        for _ in range(self.pop_size):
            self.population.append(self._random_chromosome())

        for gen in range(self.generations):
            fitnesses = []
            for chromo in self.population:
                fitnesses.append((self._fitness(chromo), chromo))
            fitnesses.sort(key=lambda x: x[0])

            if fitnesses[0][0] < self.best_fitness:
                self.best_fitness = fitnesses[0][0]
                self.best_solution = list(fitnesses[0][1])

            if gen % 20 == 0 or gen == self.generations - 1:
                avg_fit = sum(f for f, c in fitnesses) / len(fitnesses)
                print(f"[CH3] Gen {gen}: best={round(self.best_fitness, 2)}, "
                      f"avg={round(avg_fit, 2)}")
                self.generation_log.append({
                    "generation": gen,
                    "best_fitness": round(self.best_fitness, 2),
                    "avg_fitness": round(avg_fit, 2),
                })

            new_population = []
            for i in range(self.elitism_count):
                new_population.append(list(fitnesses[i][1]))

            while len(new_population) < self.pop_size:
                parent1 = self._tournament_select()
                parent2 = self._tournament_select()
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                new_population.append(child)

            self.population = new_population

        return self.best_solution, self.best_fitness


def place_ambulances(graph, n_ambulances=3):
    ga = AmbulancePlacementGA(graph, n_ambulances=n_ambulances)
    best_positions, best_fitness = ga.run()

    print(f"\n[CH3] Best ambulance positions (worst-case response: {round(best_fitness, 2)}):")
    for i, node in enumerate(best_positions):
        r, c = graph.node_coords(node)
        print(f"  Ambulance {i + 1}: node {node} ({r},{c}) "
              f"type={graph.location_type[node]}")

    max_resp, avg_resp = evaluate_placement(graph, best_positions)
    print(f"[CH3] Max response distance: {round(max_resp, 2)}")
    print(f"[CH3] Avg response distance: {round(avg_resp, 2)}")

    return best_positions, ga


def get_ambulance_coverage(graph, ambulance_positions):
    all_dists = []
    for amb in ambulance_positions:
        all_dists.append(dijkstra(graph, amb))

    coverage = {}
    for node in range(graph.total_nodes):
        best_amb = -1
        best_dist = float("inf")
        for i in range(len(ambulance_positions)):
            if all_dists[i][node] < best_dist:
                best_dist = all_dists[i][node]
                best_amb = i
        coverage[node] = {
            "nearest_ambulance": best_amb,
            "distance": best_dist,
        }

    return coverage


if __name__ == "__main__":
    print("=" * 60)
    print("  CityMind - Challenge 3: Ambulance Placement (GA)")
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

    coverage = get_ambulance_coverage(graph, positions)
    uncovered = 0
    for node in coverage:
        if coverage[node]["distance"] == float("inf"):
            uncovered += 1

    print(f"\n{'=' * 60}")
    print(f"  Ambulance placement complete")
    print(f"{'=' * 60}")
    print(f"  Positions: {positions}")
    print(f"  Uncovered nodes: {uncovered}")