import csv


class Node:
    def __init__(self, node_id, name, zone_type, elevation_m, x, y):
        self.node_id = int(node_id)
        self.name = name
        self.zone_type = zone_type
        self.elevation_m = float(elevation_m)
        self.x = float(x)
        self.y = float(y)


class Edge:
    def __init__(
        self, u, v, road_name, base_time_min, avg_elevation_m, drain_score, is_underpass
    ):
        self.u = int(u)
        self.v = int(v)
        self.road_name = road_name
        self.base_time_min = float(base_time_min)
        self.avg_elevation_m = float(avg_elevation_m)
        self.drain_score = int(drain_score)
        self.is_underpass = int(is_underpass)

        # Dynamic storm state updated by FloodPredictor before each dispatch query
        self.flood_prob = 0.0
        self.water_depth_cm = 0.0
        self.current_weight = self.base_time_min
        self.is_blocked = False


class Graph:
    """Adjacency-list graph storing Multan intersections and bidirectional roads."""

    def __init__(self):
        self.nodes = {}
        self.adj = {}
        self.unique_edges = []

    def add_node(self, node):
        self.nodes[node.node_id] = node
        if node.node_id not in self.adj:
            self.adj[node.node_id] = []

    def add_edge(self, u, v, road_name, base_time_min, avg_elevation_m, drain_score, is_underpass):
        # Store both directions so BFS, DFS, and Dijkstra treat roads as bidirectional
        forward = Edge(u, v, road_name, base_time_min, avg_elevation_m, drain_score, is_underpass)
        reverse = Edge(v, u, road_name, base_time_min, avg_elevation_m, drain_score, is_underpass)
        self.adj[int(u)].append(forward)
        self.adj[int(v)].append(reverse)
        self.unique_edges.append((forward, reverse))

    def load_from_csv(self, nodes_path, edges_path):
        with open(nodes_path, mode="r", encoding="utf-8") as nf:
            for row in csv.DictReader(nf):
                self.add_node(
                    Node(
                        row["node_id"],
                        row["name"],
                        row["zone_type"],
                        row["elevation_m"],
                        row["x"],
                        row["y"],
                    )
                )

        with open(edges_path, mode="r", encoding="utf-8") as ef:
            for row in csv.DictReader(ef):
                u = int(row["u"])
                v = int(row["v"])
                if u not in self.nodes or v not in self.nodes:
                    raise ValueError(f"Edge references missing node_id: ({u}, {v})")
                self.add_edge(
                    u,
                    v,
                    row["road_name"],
                    row["base_time_min"],
                    row["avg_elevation_m"],
                    row["drain_score"],
                    row["is_underpass"],
                )

    def reset_to_dry(self):
        # Restore every edge to dry-weather travel time and clear flood flags
        for fwd, rev in self.unique_edges:
            for edge in (fwd, rev):
                edge.flood_prob = 0.0
                edge.water_depth_cm = 0.0
                edge.current_weight = edge.base_time_min
                edge.is_blocked = False

    def get_active_edges(self, u):
        return [edge for edge in self.adj.get(u, []) if not edge.is_blocked]

    def get_rescue_hubs(self):
        return [
            nid
            for nid, node in sorted(self.nodes.items())
            if node.zone_type in ("station", "hospital")
        ]

    def get_shelters(self):
        return [
            nid
            for nid, node in sorted(self.nodes.items())
            if node.zone_type == "shelter"
        ]

    def vertex_count(self):
        return len(self.nodes)

    def edge_count(self):
        return len(self.unique_edges)


class MinHeap:
    """Custom Binary Min-Heap priority queue built from scratch (no heapq)."""

    def __init__(self):
        self.data = []

    def is_empty(self):
        return len(self.data) == 0

    def push(self, item):
        self.data.append(item)
        self._sift_up(len(self.data) - 1)

    def pop_min(self):
        if not self.data:
            raise IndexError("Cannot pop from an empty MinHeap")

        smallest = self.data[0]
        last_item = self.data.pop()
        # Move the bottom-right leaf to the root and restore the heap invariant
        if self.data:
            self.data[0] = last_item
            self._sift_down(0)
        return smallest

    def _sift_up(self, index):
        while index > 0:
            parent = (index - 1) // 2
            if self.data[index][0] < self.data[parent][0]:
                self.data[index], self.data[parent] = self.data[parent], self.data[index]
                index = parent
            else:
                break

    def _sift_down(self, index):
        n = len(self.data)
        while True:
            left = 2 * index + 1
            right = 2 * index + 2
            smallest = index

            if left < n and self.data[left][0] < self.data[smallest][0]:
                smallest = left
            if right < n and self.data[right][0] < self.data[smallest][0]:
                smallest = right

            if smallest != index:
                self.data[index], self.data[smallest] = self.data[smallest], self.data[index]
                index = smallest
            else:
                break
