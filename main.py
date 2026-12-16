import copy
import os

from src.algorithms import (
    bfs_nearest_shelter,
    bfs_stranded_zones,
    dfs_find_bridges,
    dijkstra_rescue_route,
)
from src.benchmark import print_benchmark_table, run_benchmark
from src.flood_ai import FloodPredictor, compare_with_sklearn, update_graph_for_rainfall
from src.graph import Graph
from src.visualizer import save_multan_flood_map, save_runtime_comparison

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NODES_CSV = os.path.join(BASE_DIR, "data", "nodes.csv")
EDGES_CSV = os.path.join(BASE_DIR, "data", "edges.csv")
HISTORY_CSV = os.path.join(BASE_DIR, "data", "monsoon_history.csv")


def print_banner(predictor):
    engine = predictor.engine_name()
    print("=" * 78)
    print("   ____        _ _       _     ____             _       ")
    print("  / ___|  __ _(_) | __ _| |__ |  _ \\ ___  _   _| |_ ___ ")
    print("  \\___ \\ / _` | | |/ _` | '_ \\| |_) / _ \\| | | | __/ _ \\")
    print("   ___) | (_| | | | (_| | |_) |  _ < (_) | |_| | ||  __/")
    print("  |____/ \\__,_|_|_|\\__,_|_.__/|_| \\_\\___/ \\__,_|\\__\\___|")
    print("-" * 78)
    print("  AI Urban Monsoon & Flood Rescue Router | Multan Rescue 1122 & WASA Console")
    print("  Student: Ahmad Rayan Qasim (Reg: 243557) | CS 332 DAA | Air University Multan")
    print(f"  AI Weather Engine: {engine}")
    print("=" * 78)


def format_path_names(graph, path):
    return " -> ".join(graph.nodes[nid].name for nid in path)


def run_single_scenario(graph, predictor, rainfall_mm, source=0, target=1):
    # Compute dry-weather baseline first for side-by-side delay comparison
    graph.reset_to_dry()
    dry_path, dry_time, _ = dijkstra_rescue_route(graph, source, target)

    blocked_edges = update_graph_for_rainfall(graph, rainfall_mm, predictor)
    route_path, route_time, relaxations = dijkstra_rescue_route(graph, source, target)
    stranded = bfs_stranded_zones(graph, graph.get_rescue_hubs())
    bridges = dfs_find_bridges(graph)
    shelter_path, shelter_hops = bfs_nearest_shelter(graph, source, graph.get_shelters())

    print("\n" + "=" * 78)
    print(f"  STORM REPORT | Rainfall: {rainfall_mm:.1f} mm | Query: {graph.nodes[source].name} -> {graph.nodes[target].name}")
    print("=" * 78)
    print(f"  {'Metric':<28} | {'Value'}")
    print("  " + "-" * 72)
    print(f"  {'Road Status':<28} | {len(blocked_edges)} / {graph.edge_count()} roads [BLOCKED] (>= 35.0 cm)")
    print(f"  {'Dry-Weather Baseline':<28} | {dry_time:.2f} min ({format_path_names(graph, dry_path)})")

    if route_path:
        delay = route_time - dry_time
        print(f"  {'Storm Ambulance Route':<28} | {route_time:.2f} min (+{delay:.2f} min | {relaxations} relaxations)")
        print(f"  {'Active Path':<28} | {format_path_names(graph, route_path)}")
    else:
        print(f"  {'Storm Ambulance Route':<28} | No Drivable Path — Dispatch Rescue Boat / Air Unit")

    if shelter_path:
        print(f"  {'Nearest Safe Shelter (BFS)':<28} | {graph.nodes[shelter_path[-1]].name} ({shelter_hops} hops)")
    else:
        print(f"  {'Nearest Safe Shelter (BFS)':<28} | No Reachable Shelter from {graph.nodes[source].name}")

    # Show top flooded roads
    if blocked_edges:
        print("\n  [BLOCKED] Flooded Roads (>= 35.0 cm water depth):")
        for edge in sorted(blocked_edges, key=lambda e: e.water_depth_cm, reverse=True)[:6]:
            u_name = graph.nodes[edge.u].name
            v_name = graph.nodes[edge.v].name
            print(f"    - [BLOCKED] {edge.road_name:<30} ({u_name} <-> {v_name}) | {edge.water_depth_cm:.1f} cm")
        if len(blocked_edges) > 6:
            print(f"    ... and {len(blocked_edges) - 6} more flooded roads.")

    # Show stranded neighborhoods from multi-source BFS
    if stranded:
        print(f"\n  [STRANDED] Zones Cut Off From All Rescue Hubs ({len(stranded)}):")
        for nid in stranded:
            node = graph.nodes[nid]
            print(f"    - [STRANDED] ID {nid:>2}: {node.name:<28} ({node.zone_type}) — Send Rescue Boats")
    else:
        print("\n  [STRANDED] Zones Cut Off From All Rescue Hubs: None (All 25 zones reachable)")

    # Show critical lifeline bridges from Tarjan's DFS
    if bridges:
        print(f"\n  [LIFELINE BRIDGE] Critical Cut-Edges Alert for WASA Pumps ({len(bridges)}):")
        for u, v, road_name, depth_cm in sorted(bridges, key=lambda item: item[3], reverse=True)[:6]:
            print(
                f"    - [LIFELINE BRIDGE] {road_name:<28} "
                f"({graph.nodes[u].name} <-> {graph.nodes[v].name}) | {depth_cm:.1f} cm water"
            )
        if len(bridges) > 6:
            print(f"    ... and {len(bridges) - 6} more lifeline bridges.")
    else:
        print("\n  [LIFELINE BRIDGE] Critical Cut-Edges: None (Redundant detours exist everywhere)")


def list_multan_nodes(graph):
    print("\n  Available Multan Landmarks (ID: Name [Type]):")
    for nid in sorted(graph.nodes):
        node = graph.nodes[nid]
        print(f"    {nid:>2}: {node.name:<28} [{node.zone_type}]")


def read_int_in_range(prompt, low, high):
    raw = input(prompt).strip()
    try:
        val = int(raw)
        if low <= val <= high:
            return val
    except ValueError:
        pass
    print(f"  Invalid input. Please enter a whole number between {low} and {high}.")
    return None


def handle_custom_query(graph, predictor):
    raw_rain = input("  Enter storm rainfall in mm (e.g., 85): ").strip()
    try:
        rainfall = float(raw_rain)
        if rainfall < 0 or rainfall > 500:
            print("  Please enter a realistic rainfall value between 0 and 500 mm.")
            return
    except ValueError:
        print("  Invalid rainfall number. Returning to main menu.")
        return

    list_multan_nodes(graph)
    source = read_int_in_range("  Enter Source Node ID (0-24, default 0): ", 0, 24)
    if source is None:
        return
    target = read_int_in_range("  Enter Target Node ID (0-24, default 1): ", 0, 24)
    if target is None:
        return

    run_single_scenario(graph, predictor, rainfall, source, target)


def handle_benchmark_and_plots(graph, predictor):
    print("\n  Running CLO3 Complexity Benchmark (V = 6, 8, 10, 12, 14)...")
    graph.reset_to_dry()
    results = run_benchmark(graph, sizes=(6, 8, 10, 12, 14))
    print_benchmark_table(results)

    # Prepare Before (10 mm) and After (120 mm) snapshots for the side-by-side map
    dry_copy = copy.deepcopy(graph)
    update_graph_for_rainfall(dry_copy, 10.0, predictor)
    dry_path, dry_time, _ = dijkstra_rescue_route(dry_copy, 0, 1)

    storm_copy = copy.deepcopy(graph)
    update_graph_for_rainfall(storm_copy, 120.0, predictor)
    storm_path, storm_time, _ = dijkstra_rescue_route(storm_copy, 0, 1)
    storm_stranded = bfs_stranded_zones(storm_copy, storm_copy.get_rescue_hubs())
    storm_bridges = dfs_find_bridges(storm_copy)

    map_file = save_multan_flood_map(
        dry_copy,
        dry_path,
        dry_time,
        storm_copy,
        storm_path,
        storm_time,
        storm_stranded,
        storm_bridges,
        120.0,
        output_path=os.path.join(BASE_DIR, "multan_flood_map.png"),
    )
    chart_file = save_runtime_comparison(
        results,
        output_path=os.path.join(BASE_DIR, "runtime_comparison.png"),
    )

    print(f"\n  Exported Map   : {map_file}")
    print(f"  Exported Chart : {chart_file}")


def handle_ai_validation(graph, predictor):
    """Cross-checks the closed-form flood model against a trained sklearn model."""
    raw = input("  Validate AI model at which rainfall in mm (default 65): ").strip()
    try:
        rainfall = float(raw) if raw else 65.0
    except ValueError:
        print("  Invalid number. Using 65 mm.")
        rainfall = 65.0

    rows, percent, trained_ok = compare_with_sklearn(graph, rainfall, predictor)
    if not trained_ok:
        print("\n  scikit-learn is not installed, so only the closed-form engine is available.")
        print("  This is exactly why the blueprint sigmoid is the default: the demo never crashes.")
        return

    print("\n" + "=" * 78)
    print(f"  AI MODEL VALIDATION @ {rainfall:.1f} mm — Closed-Form Sigmoid vs Trained LogisticRegression")
    print("=" * 78)
    print(f"  {'Road':<30} | {'p (formula)':>11} | {'p (trained)':>11} | {'Same call':>9}")
    print("  " + "-" * 72)
    for road_name, p_c, p_s, _d_c, _d_s, same in rows[:10]:
        print(f"  {road_name[:30]:<30} | {p_c:>11.3f} | {p_s:>11.3f} | {('YES' if same else 'NO'):>9}")
    if len(rows) > 10:
        print(f"  ... and {len(rows) - 10} more roads.")
    print("  " + "-" * 72)
    print(f"  Blocked/open decisions matching across all {len(rows)} roads: {percent:.1f}%")
    print("=" * 78)


def main():
    graph = Graph()
    graph.load_from_csv(NODES_CSV, EDGES_CSV)
    predictor = FloodPredictor(HISTORY_CSV)
    print_banner(predictor)

    while True:
        print("\n  MAIN DISPATCH MENU")
        print("    1. Run Preset Scenarios (10 mm / 65 mm / 120 mm)")
        print("    2. Custom Rainfall & Route Query")
        print("    3. Run Complexity Benchmark & Export Plots")
        print("    4. Validate AI Flood Model (Formula vs Trained)")
        print("    5. Exit")

        choice = input("\n  Select option (1-5): ").strip()

        if choice == "1":
            for rain in (10.0, 65.0, 120.0):
                run_single_scenario(graph, predictor, rain, source=0, target=1)
        elif choice == "2":
            handle_custom_query(graph, predictor)
        elif choice == "3":
            handle_benchmark_and_plots(graph, predictor)
        elif choice == "4":
            handle_ai_validation(graph, predictor)
        elif choice == "5":
            print("\n  Exiting SailabRoute Dispatch Console. Stay safe, Multan!\n")
            break
        else:
            print("  Invalid choice. Please enter 1, 2, 3, 4, or 5.")


if __name__ == "__main__":
    main()
