from src.graph import MinHeap


def bfs_stranded_zones(graph, rescue_hubs):
    """Multi-source BFS in O(V + E) returning all nodes unreachable from rescue hubs."""
    visited = {nid: False for nid in graph.nodes}
    queue = []
    head = 0

    for hub in rescue_hubs:
        if hub in visited and not visited[hub]:
            visited[hub] = True
            queue.append(hub)

    # Use a head index instead of pop(0) to keep queue dequeuing O(1)
    while head < len(queue):
        u = queue[head]
        head += 1
        for edge in graph.get_active_edges(u):
            v = edge.v
            if not visited[v]:
                visited[v] = True
                queue.append(v)

    return [nid for nid in sorted(graph.nodes) if not visited[nid]]


def bfs_nearest_shelter(graph, start_node, shelters):
    """Single-source BFS finding the minimum-hop passable path to any safe shelter."""
    shelter_set = set(shelters)
    if start_node not in graph.nodes:
        return [], -1

    visited = {nid: False for nid in graph.nodes}
    parent = {nid: -1 for nid in graph.nodes}
    queue = [start_node]
    visited[start_node] = True
    head = 0

    while head < len(queue):
        u = queue[head]
        head += 1

        if u in shelter_set:
            path = []
            curr = u
            while curr != -1:
                path.append(curr)
                curr = parent[curr]
            path.reverse()
            return path, len(path) - 1

        for edge in graph.get_active_edges(u):
            v = edge.v
            if not visited[v]:
                visited[v] = True
                parent[v] = u
                queue.append(v)

    return [], -1


def dfs_find_bridges(graph):
    """Tarjan's single-pass DFS in O(V + E) to detect critical lifeline cut-edges."""
    visited = {nid: False for nid in graph.nodes}
    disc = {nid: 0 for nid in graph.nodes}
    low = {nid: 0 for nid in graph.nodes}
    timer = [0]
    bridges = []

    def dfs(u, parent_node):
        visited[u] = True
        disc[u] = timer[0]
        low[u] = timer[0]
        timer[0] += 1

        for edge in graph.get_active_edges(u):
            v = edge.v
            if v == parent_node:
                continue

            if visited[v]:
                # Back-edge to an ancestor lowers the earliest reachable timestamp
                if disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                dfs(v, u)
                if low[v] < low[u]:
                    low[u] = low[v]
                # If v's subtree cannot reach u or above via a back-edge, (u, v) is a bridge
                if low[v] > disc[u]:
                    bridges.append((u, v, edge.road_name, edge.water_depth_cm))

    for nid in sorted(graph.nodes):
        if not visited[nid]:
            dfs(nid, -1)

    return bridges


def dijkstra_rescue_route(graph, source, target):
    """Greedy shortest path in O((V + E) log V) using custom Binary MinHeap."""
    dist = {nid: float("inf") for nid in graph.nodes}
    parent = {nid: -1 for nid in graph.nodes}

    if source not in graph.nodes or target not in graph.nodes:
        return [], float("inf"), 0

    dist[source] = 0.0
    pq = MinHeap()
    pq.push((0.0, source))
    relaxations = 0

    while not pq.is_empty():
        curr_dist, u = pq.pop_min()

        # Skip stale heap entries pushed before a shorter path to u was found
        if curr_dist > dist[u]:
            continue
        if u == target:
            break

        for edge in graph.get_active_edges(u):
            relaxations += 1
            new_dist = dist[u] + edge.current_weight
            if new_dist < dist[edge.v]:
                dist[edge.v] = new_dist
                parent[edge.v] = u
                pq.push((new_dist, edge.v))

    if dist[target] == float("inf"):
        return [], float("inf"), relaxations

    path = []
    curr = target
    while curr != -1:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return path, dist[target], relaxations


def brute_force_shortest_path(graph, source, target):
    """Explores all simple paths via unpruned DFS in O((V - 1)!) for CLO3 comparison."""
    visited = {nid: False for nid in graph.nodes}
    best_cost = [float("inf")]
    best_path = [[]]
    paths_checked = [0]

    def dfs(u, current_cost, current_path):
        if u == target:
            paths_checked[0] += 1
            if current_cost < best_cost[0]:
                best_cost[0] = current_cost
                best_path[0] = list(current_path)
            return

        visited[u] = True
        for edge in graph.get_active_edges(u):
            v = edge.v
            if not visited[v]:
                current_path.append(v)
                dfs(v, current_cost + edge.current_weight, current_path)
                current_path.pop()
        # Backtrack so other simple paths can still visit u
        visited[u] = False

    if source in graph.nodes and target in graph.nodes:
        dfs(source, 0.0, [source])

    return best_path[0], best_cost[0], paths_checked[0]
