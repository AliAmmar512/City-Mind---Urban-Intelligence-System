from challenge1 import CityGraph, CityLayoutCSP


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx = self.find(x)
        ry = self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


def get_edge_cost(graph, u, v):
    u_type = graph.location_type[u]
    v_type = graph.location_type[v]
    if u_type == "Residential" or v_type == "Residential":
        return 0.8
    return 1.0


def find_node_by_type(graph, loc_type):
    for node in range(graph.total_nodes):
        if graph.location_type[node] == loc_type:
            return node
    return None


def find_all_nodes_by_type(graph, loc_type):
    result = []
    for node in range(graph.total_nodes):
        if graph.location_type[node] == loc_type:
            result.append(node)
    return result


def kruskal_mst(graph):
    seen = set()
    edges = []
    for u in range(graph.total_nodes):
        for v in graph.adj[u]:
            if (v, u) not in seen:
                seen.add((u, v))
                cost = get_edge_cost(graph, u, v)
                edges.append((cost, u, v))
    edges.sort()

    uf = UnionFind(graph.total_nodes)
    mst_edges = []

    for cost, u, v in edges:
        if uf.union(u, v):
            mst_edges.append((u, v, cost))

    return mst_edges


def bfs_path(adj, source, target):
    visited = {source: None}
    queue = [source]
    while queue:
        current = queue.pop(0)
        if current == target:
            path = []
            node = target
            while node is not None:
                path.append(node)
                node = visited[node]
            path.reverse()
            return path
        for neighbor in adj.get(current, []):
            if neighbor not in visited:
                visited[neighbor] = current
                queue.append(neighbor)
    return None


def build_adj_from_edges(total_nodes, edges, skip_edge=None):
    adj = {}
    for n in range(total_nodes):
        adj[n] = []
    for u, v, c in edges:
        key = (min(u, v), max(u, v))
        if skip_edge is not None and key == skip_edge:
            continue
        adj[u].append(v)
        adj[v].append(u)
    return adj


def get_path_edges(path):
    edges = []
    for i in range(len(path) - 1):
        u = path[i]
        v = path[i + 1]
        edges.append((min(u, v), max(u, v)))
    return edges


def has_two_edge_disjoint_paths(total_nodes, edges, source, target):
    adj = build_adj_from_edges(total_nodes, edges)
    path1 = bfs_path(adj, source, target)
    if path1 is None:
        return False

    path1_edges = get_path_edges(path1)

    for edge in path1_edges:
        adj2 = build_adj_from_edges(total_nodes, edges, skip_edge=edge)
        path2 = bfs_path(adj2, source, target)
        if path2 is None:
            return False

    return True


def find_edge_disjoint_path(graph, mst_edges, hospital, depot):
    adj = build_adj_from_edges(graph.total_nodes, mst_edges)
    mst_path = bfs_path(adj, hospital, depot)
    if mst_path is None:
        return None

    mst_path_edge_set = set()
    for i in range(len(mst_path) - 1):
        u = mst_path[i]
        v = mst_path[i + 1]
        mst_path_edge_set.add((min(u, v), max(u, v)))

    alt_adj = {}
    for n in range(graph.total_nodes):
        alt_adj[n] = []
    for u in range(graph.total_nodes):
        for v in graph.adj[u]:
            key = (min(u, v), max(u, v))
            if key not in mst_path_edge_set:
                alt_adj[u].append(v)

    visited = {hospital: None}
    queue = [hospital]
    while queue:
        current = queue.pop(0)
        if current == depot:
            path = []
            node = depot
            while node is not None:
                path.append(node)
                node = visited[node]
            path.reverse()
            return path
        for neighbor in alt_adj.get(current, []):
            if neighbor not in visited:
                visited[neighbor] = current
                queue.append(neighbor)

    return None


def augment_for_redundancy(graph, mst_edges, hospital, depot):
    if has_two_edge_disjoint_paths(graph.total_nodes, mst_edges, hospital, depot):
        return mst_edges, []

    alt_path = find_edge_disjoint_path(graph, mst_edges, hospital, depot)
    if alt_path is None:
        print("  WARNING: No edge-disjoint alternative path exists in the full grid")
        return mst_edges, []

    mst_edge_set = set()
    for u, v, c in mst_edges:
        mst_edge_set.add((min(u, v), max(u, v)))

    added_edges = []
    current_edges = list(mst_edges)

    for i in range(len(alt_path) - 1):
        u = alt_path[i]
        v = alt_path[i + 1]
        key = (min(u, v), max(u, v))
        if key not in mst_edge_set:
            cost = get_edge_cost(graph, u, v)
            current_edges.append((u, v, cost))
            mst_edge_set.add(key)
            added_edges.append((u, v, cost))

    return current_edges, added_edges


def validate_network(graph, road_edges, hospital, depot):
    adj = build_adj_from_edges(graph.total_nodes, road_edges)

    connected_nodes = set()
    queue = [0]
    connected_nodes.add(0)
    while queue:
        current = queue.pop(0)
        for neighbor in adj.get(current, []):
            if neighbor not in connected_nodes:
                connected_nodes.add(neighbor)
                queue.append(neighbor)

    all_connected = len(connected_nodes) == graph.total_nodes
    two_paths = has_two_edge_disjoint_paths(graph.total_nodes, road_edges, hospital, depot)
    total_cost = sum(c for u, v, c in road_edges)

    return all_connected, two_paths, total_cost


def build_road_network(graph):
    hospital = find_node_by_type(graph, "Hospital")
    depot = find_node_by_type(graph, "AmbulanceDepot")

    if hospital is None:
        print("ERROR: No Hospital found in the city graph")
        return None
    if depot is None:
        print("ERROR: No AmbulanceDepot found in the city graph")
        return None

    print("Primary Hospital at node:", hospital, graph.node_coords(hospital))
    print("Ambulance Depot at node:", depot, graph.node_coords(depot))
    print()

    mst_edges = kruskal_mst(graph)
    mst_cost = sum(c for u, v, c in mst_edges)
    print("Phase 1 - Kruskal's MST")
    print("  MST edges:", len(mst_edges))
    print("  MST total cost:", round(mst_cost, 2))
    print()

    final_edges, added_edges = augment_for_redundancy(graph, mst_edges, hospital, depot)

    print("Phase 2 - Redundancy Augmentation")
    if added_edges:
        for e in added_edges:
            print("  Added edge:", e[0], "->", e[1], "| cost:", e[2])
        print("  Total redundancy edges added:", len(added_edges))
    else:
        print("  Two independent paths already exist or no augmentation needed")
    print()

    all_conn, two_paths, total_cost = validate_network(graph, final_edges, hospital, depot)
    print("Validation")
    print("  All nodes connected:", all_conn)
    print("  Two edge-disjoint paths (Hospital <-> Depot):", two_paths)
    print("  Total network cost:", round(total_cost, 2))
    print("  Total edges in network:", len(final_edges))

    return final_edges


def apply_road_network_to_graph(graph, road_edges):
    road_set = set()
    for u, v, cost in road_edges:
        road_set.add((min(u, v), max(u, v)))
        graph.adj[u][v] = cost
        graph.adj[v][u] = cost
    graph._notify("road_network_built", {"edge_count": len(road_edges)})
    return road_set


def get_road_network_stats(graph, road_edges):
    total_cost = sum(c for u, v, c in road_edges)
    mst_count = graph.total_nodes - 1
    redundancy_count = len(road_edges) - mst_count
    if redundancy_count < 0:
        redundancy_count = 0
    return {
        "total_edges": len(road_edges),
        "mst_edges": mst_count,
        "redundancy_edges": redundancy_count,
        "total_cost": round(total_cost, 2),
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  CityMind - Challenge 2: Road Network Optimization")
    print("=" * 60)

    graph = CityGraph(n=15)
    print(f"\nGrid: {graph.n}x{graph.n} ({graph.total_nodes} nodes)")

    print("\n--- Running Challenge 1 (CSP) first ---")
    csp = CityLayoutCSP(graph)
    csp.solve(use_min_counts=True)
    graph.print_grid()

    print("\n--- Running Challenge 2 (Road Network) ---\n")
    road_edges = build_road_network(graph)

    if road_edges:
        road_set = apply_road_network_to_graph(graph, road_edges)
        stats = get_road_network_stats(graph, road_edges)
        print()
        print("=" * 60)
        print("  Road network built successfully")
        print("=" * 60)
        print(f"  MST edges       : {stats['mst_edges']}")
        print(f"  Redundancy edges: {stats['redundancy_edges']}")
        print(f"  Total cost      : {stats['total_cost']}")