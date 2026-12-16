import os
import sys
import time

# Allow running directly via `python src/benchmark.py` or imported from `main.py`
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.algorithms import brute_force_shortest_path, dijkstra_rescue_route
from src.graph import Graph, Node


def build_benchmark_subgraph(full_graph, num_vertices):
    """Builds a connected V-vertex road subgraph preserving Multan edges + grid chords."""
    sub = Graph()
    existing_pairs = set()

    for nid in range(num_vertices):
        orig = full_graph.nodes[nid]
        sub.add_node(Node(orig.node_id, orig.name, orig.zone_type, orig.elevation_m, orig.x, orig.y))

    for fwd, _ in full_graph.unique_edges:
        if fwd.u < num_vertices and fwd.v < num_vertices:
            pair = (min(fwd.u, fwd.v), max(fwd.u, fwd.v))
            if pair not in existing_pairs:
                sub.add_edge(
                    fwd.u,
                    fwd.v,
                    fwd.road_name,
                    fwd.base_time_min,
                    fwd.avg_elevation_m,
                    fwd.drain_score,
                    fwd.is_underpass,
                )
                existing_pairs.add(pair)

    # Ensure sparse urban connectivity (~2 edges per vertex) so subgraphs stay connected across V
    for i in range(num_vertices - 1):
        for offset in (1, 2):
            j = i + offset
            if j < num_vertices:
                pair = (i, j)
                if pair not in existing_pairs:
                    weight = 3.5 + ((i + j) % 5) * 0.8
                    sub.add_edge(i, j, f"Grid_Link_{i}_{j}", weight, 126.0, 4, 0)
                    existing_pairs.add(pair)

    return sub


def run_benchmark(full_graph, sizes=(6, 8, 10, 12, 14)):
    """Compares Dijkstra vs Brute-Force DFS across V = 6, 8, 10, 12, 14."""
    results = []

    for v_count in sizes:
        sub = build_benchmark_subgraph(full_graph, v_count)
        source = 0
        target = v_count - 1

        # Average Dijkstra across 50 runs so sub-millisecond timing stays accurate
        d_repeats = 50
        t0 = time.perf_counter()
        d_path, d_cost, d_relax = [], float("inf"), 0
        for _ in range(d_repeats):
            d_path, d_cost, d_relax = dijkstra_rescue_route(sub, source, target)
        dijkstra_ms = ((time.perf_counter() - t0) * 1000.0) / d_repeats

        t1 = time.perf_counter()
        bf_path, bf_cost, bf_paths = brute_force_shortest_path(sub, source, target)
        brute_ms = (time.perf_counter() - t1) * 1000.0

        results.append(
            {
                "V": v_count,
                "E": sub.edge_count(),
                "dijkstra_ms": dijkstra_ms,
                "dijkstra_relaxations": d_relax,
                "brute_ms": brute_ms,
                "brute_paths_checked": bf_paths,
                "optimal_cost": d_cost,
                "costs_match": abs(d_cost - bf_cost) < 1e-6,
            }
        )

    return results


def print_benchmark_table(results):
    print("\n" + "=" * 86)
    print("  CLO3 EMPIRICAL COMPLEXITY BENCHMARK: DIJKSTRA O((V+E) log V) vs BRUTE-FORCE O((V-1)!)")
    print("=" * 86)
    header = (
        f"{'V':>4} | {'E':>4} | {'Dijkstra (ms)':>14} | {'Relaxations':>11} | "
        f"{'Brute-Force (ms)':>16} | {'Paths Checked':>13} | {'Match':>5}"
    )
    print(header)
    print("-" * 86)
    for row in results:
        match_flag = "YES" if row["costs_match"] else "NO"
        print(
            f"{row['V']:>4} | {row['E']:>4} | {row['dijkstra_ms']:>14.4f} | "
            f"{row['dijkstra_relaxations']:>11d} | {row['brute_ms']:>16.3f} | "
            f"{row['brute_paths_checked']:>13d} | {match_flag:>5}"
        )
    print("=" * 86)


if __name__ == "__main__":
    g = Graph()
    g.load_from_csv(
        os.path.join(PROJECT_ROOT, "data", "nodes.csv"),
        os.path.join(PROJECT_ROOT, "data", "edges.csv"),
    )
    rows = run_benchmark(g)
    print_benchmark_table(rows)
