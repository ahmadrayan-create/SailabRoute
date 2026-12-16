import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Colorblind-safe Okabe-Ito inspired palette
COLOR_ACTIVE_ROAD = "#94A3B8"
COLOR_FLOODED_ROAD = "#D55E00"
COLOR_AMBULANCE_PATH = "#009E73"
COLOR_BRIDGE_ROAD = "#CC79A7"
COLOR_NORMAL_NODE = "#334155"
COLOR_HUB_NODE = "#0072B2"
COLOR_SHELTER_NODE = "#56B4E9"
COLOR_STRANDED_NODE = "#E69F00"


def _draw_city_panel(ax, graph, path, stranded_ids, bridges, title):
    path_edges = set()
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        path_edges.add((min(u, v), max(u, v)))

    bridge_edges = {(min(u, v), max(u, v)) for u, v, _, _ in bridges}
    stranded_set = set(stranded_ids)

    # Draw road segments in layers: normal -> bridges -> flooded -> ambulance route
    for fwd, _ in graph.unique_edges:
        u_node = graph.nodes[fwd.u]
        v_node = graph.nodes[fwd.v]
        pair = (min(fwd.u, fwd.v), max(fwd.u, fwd.v))

        if fwd.is_blocked:
            ax.plot(
                [u_node.x, v_node.x],
                [u_node.y, v_node.y],
                color=COLOR_FLOODED_ROAD,
                linestyle="--",
                linewidth=1.8,
                alpha=0.85,
                zorder=2,
            )
        elif pair in path_edges:
            ax.plot(
                [u_node.x, v_node.x],
                [u_node.y, v_node.y],
                color=COLOR_AMBULANCE_PATH,
                linestyle="-",
                linewidth=4.0,
                alpha=0.95,
                zorder=4,
            )
        elif pair in bridge_edges:
            ax.plot(
                [u_node.x, v_node.x],
                [u_node.y, v_node.y],
                color=COLOR_BRIDGE_ROAD,
                linestyle="-.",
                linewidth=2.2,
                alpha=0.9,
                zorder=3,
            )
        else:
            ax.plot(
                [u_node.x, v_node.x],
                [u_node.y, v_node.y],
                color=COLOR_ACTIVE_ROAD,
                linestyle="-",
                linewidth=1.2,
                alpha=0.75,
                zorder=1,
            )

    # Custom label offsets prevent overlapping landmark text on crowded central chowks
    label_offsets = {
        0: (0.0, 0.24),
        1: (-0.15, -0.34),
        2: (0.05, 0.24),
        3: (0.20, 0.20),
        4: (0.0, -0.34),
        5: (0.0, 0.26),
        6: (0.18, 0.18),
        7: (0.18, -0.26),
        8: (0.18, -0.26),
        9: (-0.25, 0.24),
        10: (0.0, 0.25),
        11: (0.0, 0.25),
        12: (0.20, 0.20),
        13: (0.20, 0.22),
        14: (0.0, -0.32),
        15: (-0.20, 0.25),
        16: (0.20, -0.28),
        17: (0.0, -0.32),
        18: (0.0, -0.32),
        19: (-0.30, 0.22),
        20: (0.0, -0.34),
        21: (-0.15, 0.26),
        22: (0.15, 0.24),
        23: (0.0, -0.34),
        24: (0.0, -0.34),
    }

    for nid, node in graph.nodes.items():
        if nid in stranded_set:
            marker, color, size = "D", COLOR_STRANDED_NODE, 95
        elif node.zone_type in ("station", "hospital"):
            marker, color, size = "s", COLOR_HUB_NODE, 105
        elif node.zone_type == "shelter":
            marker, color, size = "^", COLOR_SHELTER_NODE, 105
        else:
            marker, color, size = "o", COLOR_NORMAL_NODE, 60

        ax.scatter(
            node.x,
            node.y,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidths=0.9,
            s=size,
            zorder=5,
        )

        dx, dy = label_offsets.get(nid, (0.0, 0.22))
        short_label = f"{nid}: {node.name.replace('_', ' ')}"
        ax.text(
            node.x + dx,
            node.y + dy,
            short_label,
            fontsize=6.6,
            fontweight="bold" if (nid in path or nid in stranded_set) else "normal",
            ha="center",
            va="center",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.78),
            zorder=6,
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Multan East-West Grid (km)", fontsize=9)
    ax.set_ylabel("Multan South-North Grid (km)", fontsize=9)
    ax.set_xlim(0.0, 9.6)
    ax.set_ylim(0.3, 10.1)
    ax.grid(True, linestyle=":", alpha=0.4)


def save_multan_flood_map(
    dry_graph,
    dry_path,
    dry_time,
    storm_graph,
    storm_path,
    storm_time,
    storm_stranded,
    storm_bridges,
    storm_rainfall_mm,
    output_path="multan_flood_map.png",
):
    """Generates a side-by-side Before vs. After monsoon map at 220 DPI."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6))
    fig.patch.set_facecolor("white")

    dry_title = f"BEFORE STORM (10 mm Light Rain)\nRoute: {dry_time:.2f} min | Blocked: 0 | Stranded: 0"
    storm_blocked = sum(1 for fwd, _ in storm_graph.unique_edges if fwd.is_blocked)
    route_text = f"{storm_time:.2f} min" if storm_path else "No Drivable Path"
    storm_title = (
        f"AFTER STORM ({storm_rainfall_mm:.0f} mm Monsoon)\n"
        f"Route: {route_text} | Blocked: {storm_blocked} | Stranded: {len(storm_stranded)}"
    )

    _draw_city_panel(axes[0], dry_graph, dry_path, [], [], dry_title)
    _draw_city_panel(axes[1], storm_graph, storm_path, storm_stranded, storm_bridges, storm_title)

    legend_handles = [
        Line2D([0], [0], color=COLOR_AMBULANCE_PATH, lw=3.8, label="Active Ambulance Route (Dijkstra)"),
        Line2D([0], [0], color=COLOR_FLOODED_ROAD, lw=2.0, ls="--", label="Flooded Road (>= 35 cm, Blocked)"),
        Line2D([0], [0], color=COLOR_BRIDGE_ROAD, lw=2.2, ls="-.", label="Lifeline Bridge (Tarjan DFS)"),
        Line2D([0], [0], color=COLOR_ACTIVE_ROAD, lw=1.5, label="Passable City Road"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COLOR_HUB_NODE, ms=8, label="Rescue HQ / Hospital"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=COLOR_SHELTER_NODE, ms=8, label="Elevated Safe Shelter"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=COLOR_STRANDED_NODE, ms=8, label="Stranded Zone (BFS Alert)"),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "SailabRoute Multan Monsoon Emergency Dispatch — Before vs. After Storm Analysis",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    return os.path.abspath(output_path)


def save_runtime_comparison(benchmark_results, output_path="runtime_comparison.png"):
    """Plots empirical runtime of Dijkstra vs. Brute-Force DFS across subgraph sizes V."""
    v_vals = [row["V"] for row in benchmark_results]
    d_ms = [row["dijkstra_ms"] for row in benchmark_results]
    bf_ms = [row["brute_ms"] for row in benchmark_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.patch.set_facecolor("white")

    # Left panel: linear scale shows the dramatic factorial blowup
    ax1.plot(v_vals, bf_ms, marker="o", linewidth=2.4, color=COLOR_FLOODED_ROAD, label="Brute-Force DFS O((V-1)!)")
    ax1.plot(v_vals, d_ms, marker="s", linewidth=2.4, color=COLOR_AMBULANCE_PATH, label="Dijkstra + MinHeap O((V+E) log V)")
    for v, y in zip(v_vals, bf_ms):
        ax1.annotate(f"{y:.2f} ms", (v, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax1.set_title("Linear Scale Runtime Comparison", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Subgraph Size (Number of Vertices V)", fontsize=9.5)
    ax1.set_ylabel("Execution Time (milliseconds)", fontsize=9.5)
    ax1.set_xticks(v_vals)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    # Right panel: log scale makes Dijkstra's sub-millisecond stability readable
    ax2.plot(v_vals, bf_ms, marker="o", linewidth=2.4, color=COLOR_FLOODED_ROAD, label="Brute-Force DFS O((V-1)!)")
    ax2.plot(v_vals, d_ms, marker="s", linewidth=2.4, color=COLOR_AMBULANCE_PATH, label="Dijkstra + MinHeap O((V+E) log V)")
    ax2.set_yscale("log")
    ax2.set_title("Log-Scale Growth Rate (CLO3 Analysis)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Subgraph Size (Number of Vertices V)", fontsize=9.5)
    ax2.set_ylabel("Execution Time (ms, log scale)", fontsize=9.5)
    ax2.set_xticks(v_vals)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "SailabRoute Empirical Efficiency: Greedy Dijkstra vs. Brute-Force All-Paths DFS",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    return os.path.abspath(output_path)
