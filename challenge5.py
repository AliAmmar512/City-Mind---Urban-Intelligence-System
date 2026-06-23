from challenge1 import CityGraph, CityLayoutCSP
from challenge2 import build_road_network, apply_road_network_to_graph
import random
import math


def bfs_shortest_distance(graph, source):
    dist = [-1] * graph.total_nodes
    dist[source] = 0
    queue = [source]
    while queue:
        current = queue.pop(0)
        for neighbor in graph.adj[current]:
            if dist[neighbor] == -1 and graph.accessible[neighbor]:
                dist[neighbor] = dist[current] + 1
                queue.append(neighbor)
    return dist


def extract_features(graph):
    industrials = []
    for node in range(graph.total_nodes):
        if graph.location_type[node] == "Industrial":
            industrials.append(node)

    industrial_dist = [999] * graph.total_nodes
    for ind_node in industrials:
        dists = bfs_shortest_distance(graph, ind_node)
        for node in range(graph.total_nodes):
            if dists[node] != -1 and dists[node] < industrial_dist[node]:
                industrial_dist[node] = dists[node]

    features = []
    for node in range(graph.total_nodes):
        pop = graph.population_density[node]
        dist_ind = industrial_dist[node]
        ind_count = 0
        nearby = graph.nodes_within_hops(node, 3)
        for nb in nearby:
            if graph.location_type[nb] == "Industrial":
                ind_count += 1

        has_hospital = 0
        for nb in nearby:
            if graph.location_type[nb] == "Hospital":
                has_hospital = 1
                break

        has_school = 0
        for nb in nearby:
            if graph.location_type[nb] == "School":
                has_school = 1
                break

        features.append([pop, dist_ind, ind_count, has_hospital, has_school])

    return features


class KMeansClustering:
    def __init__(self, k=3, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroids = []
        self.labels = []

    def _distance(self, a, b):
        total = 0
        for i in range(len(a)):
            total += (a[i] - b[i]) ** 2
        return math.sqrt(total)

    def _normalize(self, data):
        n_features = len(data[0])
        mins = [999999] * n_features
        maxs = [-999999] * n_features
        for row in data:
            for i in range(n_features):
                if row[i] < mins[i]:
                    mins[i] = row[i]
                if row[i] > maxs[i]:
                    maxs[i] = row[i]

        self.mins = mins
        self.maxs = maxs

        normalized = []
        for row in data:
            new_row = []
            for i in range(n_features):
                if maxs[i] - mins[i] == 0:
                    new_row.append(0.0)
                else:
                    new_row.append((row[i] - mins[i]) / (maxs[i] - mins[i]))
            normalized.append(new_row)
        return normalized

    def fit(self, data):
        normalized = self._normalize(data)
        n_features = len(normalized[0])

        indices = random.sample(range(len(normalized)), self.k)
        self.centroids = [list(normalized[i]) for i in indices]

        for iteration in range(self.max_iter):
            self.labels = []
            for point in normalized:
                best_cluster = 0
                best_dist = self._distance(point, self.centroids[0])
                for c in range(1, self.k):
                    d = self._distance(point, self.centroids[c])
                    if d < best_dist:
                        best_dist = d
                        best_cluster = c
                self.labels.append(best_cluster)

            new_centroids = [[0.0] * n_features for _ in range(self.k)]
            counts = [0] * self.k
            for i, point in enumerate(normalized):
                cluster = self.labels[i]
                counts[cluster] += 1
                for j in range(n_features):
                    new_centroids[cluster][j] += point[j]

            changed = False
            for c in range(self.k):
                if counts[c] > 0:
                    for j in range(n_features):
                        new_centroids[c][j] /= counts[c]
                    if self._distance(new_centroids[c], self.centroids[c]) > 0.001:
                        changed = True
                    self.centroids[c] = new_centroids[c]

            if not changed:
                break

        return self.labels

    def get_cluster_stats(self, data):
        stats = {}
        for c in range(self.k):
            members = [data[i] for i in range(len(data)) if self.labels[i] == c]
            if members:
                avg_pop = sum(m[0] for m in members) / len(members)
                avg_ind_dist = sum(m[1] for m in members) / len(members)
                stats[c] = {
                    "count": len(members),
                    "avg_population": round(avg_pop, 1),
                    "avg_industrial_dist": round(avg_ind_dist, 1),
                }
        return stats


def generate_crime_scores(graph, features):
    scores = []
    for i in range(graph.total_nodes):
        pop = features[i][0]
        dist_ind = features[i][1]
        ind_count = features[i][2]
        has_hospital = features[i][3]
        has_school = features[i][4]

        score = 0.0
        score += (pop / 100.0) * 0.35
        if dist_ind <= 2:
            score += 0.25
        elif dist_ind <= 4:
            score += 0.10
        score += min(ind_count / 5.0, 1.0) * 0.20
        if has_hospital == 0:
            score += 0.10
        if has_school == 0:
            score += 0.10

        score += random.uniform(-0.05, 0.05)
        score = max(0.0, min(1.0, score))
        scores.append(score)
    return scores


def scores_to_labels(scores):
    labels = []
    for s in scores:
        if s >= 0.6:
            labels.append("High")
        elif s >= 0.35:
            labels.append("Medium")
        else:
            labels.append("Low")
    return labels


class SimpleDecisionTree:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def _gini(self, groups, classes):
        total = sum(len(g) for g in groups)
        if total == 0:
            return 0
        gini = 0.0
        for group in groups:
            size = len(group)
            if size == 0:
                continue
            score = 0.0
            for c in classes:
                count = 0
                for row in group:
                    if row[-1] == c:
                        count += 1
                p = count / size
                score += p * p
            gini += (1.0 - score) * (size / total)
        return gini

    def _split(self, dataset, feature_idx, threshold):
        left = []
        right = []
        for row in dataset:
            if row[feature_idx] < threshold:
                left.append(row)
            else:
                right.append(row)
        return left, right

    def _best_split(self, dataset):
        classes = list(set(row[-1] for row in dataset))
        best_idx = 0
        best_thresh = 0
        best_gini = 999
        best_groups = None

        n_features = len(dataset[0]) - 1
        for idx in range(n_features):
            values = sorted(set(row[idx] for row in dataset))
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0
                left, right = self._split(dataset, idx, threshold)
                gini = self._gini([left, right], classes)
                if gini < best_gini:
                    best_gini = gini
                    best_idx = idx
                    best_thresh = threshold
                    best_groups = (left, right)

        if best_groups is None:
            best_groups = (dataset, [])

        return {
            "feature": best_idx,
            "threshold": best_thresh,
            "groups": best_groups,
        }

    def _majority_class(self, group):
        labels = [row[-1] for row in group]
        counts = {}
        for l in labels:
            counts[l] = counts.get(l, 0) + 1
        return max(counts, key=counts.get)

    def _build_tree(self, dataset, depth):
        if len(dataset) == 0:
            return "Low"

        classes = set(row[-1] for row in dataset)
        if len(classes) == 1:
            return dataset[0][-1]

        if depth >= self.max_depth or len(dataset) <= 2:
            return self._majority_class(dataset)

        split = self._best_split(dataset)
        left_group, right_group = split["groups"]

        if len(left_group) == 0 or len(right_group) == 0:
            combined = left_group + right_group
            return self._majority_class(combined)

        node = {
            "feature": split["feature"],
            "threshold": split["threshold"],
            "left": self._build_tree(left_group, depth + 1),
            "right": self._build_tree(right_group, depth + 1),
        }
        return node

    def fit(self, X, y):
        dataset = []
        for i in range(len(X)):
            row = list(X[i]) + [y[i]]
            dataset.append(row)
        self.tree = self._build_tree(dataset, 0)

    def _predict_one(self, node, row):
        if not isinstance(node, dict):
            return node
        if row[node["feature"]] < node["threshold"]:
            return self._predict_one(node["left"], row)
        else:
            return self._predict_one(node["right"], row)

    def predict(self, X):
        results = []
        for row in X:
            results.append(self._predict_one(self.tree, row))
        return results

    def accuracy(self, X, y):
        preds = self.predict(X)
        correct = 0
        for i in range(len(y)):
            if preds[i] == y[i]:
                correct += 1
        return correct / len(y) if len(y) > 0 else 0


def predict_crime_risk(graph):
    print("[CH5] Extracting features...")
    features = extract_features(graph)

    print("[CH5] Running K-Means clustering (K=3)...")
    cluster_features = [[f[0], f[1], f[2]] for f in features]
    kmeans = KMeansClustering(k=3, max_iter=100)
    cluster_labels = kmeans.fit(cluster_features)

    stats = kmeans.get_cluster_stats(cluster_features)
    print("[CH5] Cluster stats:")
    for c, s in stats.items():
        print(f"  Cluster {c}: {s['count']} nodes, avg pop={s['avg_population']}, avg ind_dist={s['avg_industrial_dist']}")

    print("[CH5] Generating synthetic crime data...")
    crime_scores = generate_crime_scores(graph, features)
    crime_labels = scores_to_labels(crime_scores)

    print("[CH5] Training Decision Tree classifier...")
    split_point = int(len(features) * 0.8)
    indices = list(range(len(features)))
    random.shuffle(indices)
    train_idx = indices[:split_point]
    test_idx = indices[split_point:]

    X_train = [features[i] for i in train_idx]
    y_train = [crime_labels[i] for i in train_idx]
    X_test = [features[i] for i in test_idx]
    y_test = [crime_labels[i] for i in test_idx]

    tree = SimpleDecisionTree(max_depth=6)
    tree.fit(X_train, y_train)

    train_acc = tree.accuracy(X_train, y_train)
    test_acc = tree.accuracy(X_test, y_test)
    print(f"[CH5] Train accuracy: {round(train_acc * 100, 1)}%")
    print(f"[CH5] Test accuracy:  {round(test_acc * 100, 1)}%")

    predictions = tree.predict(features)

    # Write cluster IDs back to the shared graph
    print("[CH5] Writing cluster IDs to shared graph...")
    for node in range(graph.total_nodes):
        graph.cluster_id[node] = cluster_labels[node]

    risk_map = {"High": 0.8, "Medium": 0.4, "Low": 0.1}
    print("[CH5] Writing risk indices to shared graph...")
    for node in range(graph.total_nodes):
        graph.risk_index[node] = risk_map[predictions[node]]

    graph.update_edge_weights_with_risk()

    counts = {"High": 0, "Medium": 0, "Low": 0}
    for p in predictions:
        counts[p] += 1
    print(f"[CH5] Risk distribution: {counts}")

    return predictions, tree, kmeans



def deploy_police(graph, predictions, n_officers=10):
    scored = []
    for node in range(graph.total_nodes):
        scored.append((graph.risk_index[node], graph.population_density[node], node))
    scored.sort(reverse=True)

    police_nodes = []
    for i in range(min(n_officers, len(scored))):
        police_nodes.append(scored[i][2])

    print(f"[CH5] Deployed {len(police_nodes)} police officers to nodes:")
    for node in police_nodes:
        r, c = graph.node_coords(node)
        print(f"  Node {node} ({r},{c}) - risk={graph.risk_index[node]}, type={graph.location_type[node]}")

    return police_nodes


def get_risk_stats(graph, predictions):
    counts = {"High": 0, "Medium": 0, "Low": 0}
    for p in predictions:
        counts[p] += 1
    return counts


if __name__ == "__main__":
    print("=" * 60)
    print("  CityMind - Challenge 5: Crime Risk Prediction")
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
    police_nodes = deploy_police(graph, predictions)

    print("\n" + "=" * 60)
    print("  Risk prediction complete")
    print("=" * 60)
    stats = get_risk_stats(graph, predictions)
    print(f"  High risk zones : {stats['High']}")
    print(f"  Medium risk zones: {stats['Medium']}")
    print(f"  Low risk zones  : {stats['Low']}")
    print(f"  Police deployed : {len(police_nodes)} officers")