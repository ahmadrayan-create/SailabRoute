import copy
import math
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from src.algorithms import (
    bfs_nearest_shelter,
    bfs_stranded_zones,
    dfs_find_bridges,
    dijkstra_rescue_route,
)
from src.benchmark import run_benchmark
from src.flood_ai import FloodPredictor, update_graph_for_rainfall
from src.graph import Graph


PROJECT_ROOT = Path(__file__).resolve().parent
NODES_CSV = PROJECT_ROOT / "data" / "nodes.csv"
EDGES_CSV = PROJECT_ROOT / "data" / "edges.csv"
HISTORY_CSV = PROJECT_ROOT / "data" / "monsoon_history.csv"


def format_route(graph, path):
    return " -> ".join(graph.nodes[node_id].name for node_id in path)


def format_benchmark(results):
    lines = [
        "COMPLEXITY BENCHMARK",
        "V  | Dijkstra (ms) | Brute force (ms) | Match",
        "---+---------------+------------------+------",
    ]
    for row in results:
        match = "YES" if row["costs_match"] else "NO"
        lines.append(
            f'{row["V"]:>2} | {row["dijkstra_ms"]:>13.4f} | '
            f'{row["brute_ms"]:>16.3f} | {match}'
        )
    return "\n".join(lines)


class DispatchApp:
    def __init__(self, root, graph, predictor):
        self.root = root
        self.graph = graph
        self.predictor = predictor
        self.node_choices = {
            f"{node_id}: {node.name}": node_id
            for node_id, node in sorted(graph.nodes.items())
        }
        self.map_image = None
        self.rainfall_text = tk.StringVar(value="65.0")
        self.status_text = tk.StringVar(value=f"Ready | AI engine: {predictor.engine_name()}")

        root.title("SailabRoute Flood Dispatch")
        root.geometry("1120x780")
        root.minsize(850, 600)
        self.build_window()
        self.show_report(
            "Choose rainfall and landmarks, then select Run Dispatch.\n"
            "Use Run Benchmark & Export Plots to create the benchmark charts and flood map."
        )

    def build_window(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="SailabRoute Flood Dispatch",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        controls = ttk.LabelFrame(outer, text="Dispatch settings", padding=10)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Rainfall (mm)").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.rainfall_text, width=10).grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        self.rainfall_scale = ttk.Scale(
            controls,
            from_=0.0,
            to=500.0,
            command=self.on_rainfall_scale,
        )
        self.rainfall_scale.set(65.0)
        self.rainfall_scale.grid(row=1, column=1, sticky="ew", padx=(0, 12))

        presets = ttk.Frame(controls)
        presets.grid(row=1, column=2, sticky="w")
        for value in (10.0, 65.0, 120.0):
            ttk.Button(
                presets,
                text=f"{value:.0f} mm",
                command=lambda rain=value: self.set_rainfall(rain),
            ).pack(side="left", padx=3)

        ttk.Label(controls, text="Source").grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Label(controls, text="Target").grid(row=2, column=1, sticky="w", pady=(10, 0))
        choices = list(self.node_choices)
        self.source_choice = tk.StringVar(value=choices[0] if choices else "")
        self.target_choice = tk.StringVar(value=choices[1] if len(choices) > 1 else "")
        ttk.Combobox(
            controls,
            textvariable=self.source_choice,
            values=choices,
            state="readonly",
            width=36,
        ).grid(row=3, column=0, sticky="ew", padx=(0, 10))
        ttk.Combobox(
            controls,
            textvariable=self.target_choice,
            values=choices,
            state="readonly",
            width=36,
        ).grid(row=3, column=1, sticky="ew", padx=(0, 10))

        ttk.Button(
            controls,
            text="Run Dispatch",
            command=self.run_dispatch,
        ).grid(row=3, column=2, sticky="ew", padx=3)
        ttk.Button(
            controls,
            text="Run Benchmark & Export Plots",
            command=self.run_benchmark_and_plots,
        ).grid(row=3, column=3, sticky="ew", padx=3)
        controls.columnconfigure(1, weight=1)

        content = ttk.Panedwindow(outer, orient="horizontal")
        content.pack(fill="both", expand=True)

        report_frame = ttk.LabelFrame(content, text="Dispatch report", padding=6)
        self.report = tk.Text(
            report_frame,
            wrap="word",
            font=("Consolas", 10),
            state="disabled",
        )
        report_scroll = ttk.Scrollbar(
            report_frame,
            orient="vertical",
            command=self.report.yview,
        )
        self.report.configure(yscrollcommand=report_scroll.set)
        self.report.pack(side="left", fill="both", expand=True)
        report_scroll.pack(side="right", fill="y")
        content.add(report_frame, weight=3)

        map_frame = ttk.LabelFrame(content, text="Flood map preview", padding=6)
        self.map_label = ttk.Label(
            map_frame,
            text="Run the benchmark to generate and display the flood map.",
            anchor="center",
            justify="center",
            wraplength=360,
        )
        self.map_label.pack(fill="both", expand=True)
        content.add(map_frame, weight=2)

        ttk.Label(outer, textvariable=self.status_text, relief="sunken").pack(
            fill="x", pady=(8, 0)
        )

    def set_rainfall(self, rainfall):
        self.rainfall_text.set(f"{rainfall:.1f}")
        self.rainfall_scale.set(rainfall)

    def on_rainfall_scale(self, value):
        self.rainfall_text.set(f"{float(value):.1f}")

    def show_report(self, text):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", text)
        self.report.configure(state="disabled")

    def show_error(self, title, error):
        self.status_text.set(str(error))
        messagebox.showerror(title, str(error), parent=self.root)

    def run_dispatch(self):
        try:
            rainfall = float(self.rainfall_text.get())
            if not math.isfinite(rainfall) or not 0.0 <= rainfall <= 500.0:
                raise ValueError("Rainfall must be a number between 0 and 500 mm.")
            if self.source_choice.get() not in self.node_choices:
                raise ValueError("Choose a valid source landmark.")
            if self.target_choice.get() not in self.node_choices:
                raise ValueError("Choose a valid target landmark.")

            source = self.node_choices[self.source_choice.get()]
            target = self.node_choices[self.target_choice.get()]
            self.graph.reset_to_dry()
            dry_path, dry_time, _ = dijkstra_rescue_route(self.graph, source, target)
            blocked_edges = update_graph_for_rainfall(
                self.graph, rainfall, self.predictor
            )
            route, route_time, _ = dijkstra_rescue_route(self.graph, source, target)
            stranded = bfs_stranded_zones(
                self.graph, self.graph.get_rescue_hubs()
            )
            bridges = dfs_find_bridges(self.graph)
            shelter_path, shelter_hops = bfs_nearest_shelter(
                self.graph, source, self.graph.get_shelters()
            )
            self.show_report(
                self.build_dispatch_report(
                    rainfall,
                    source,
                    target,
                    dry_path,
                    dry_time,
                    route,
                    route_time,
                    blocked_edges,
                    stranded,
                    bridges,
                    shelter_path,
                    shelter_hops,
                )
            )
            self.status_text.set(
                f"Dispatch complete: {len(blocked_edges)} of "
                f"{self.graph.edge_count()} roads blocked."
            )
        except (ValueError, KeyError, OSError) as error:
            self.show_error("Dispatch input or route error", error)

    def build_dispatch_report(
        self,
        rainfall,
        source,
        target,
        dry_path,
        dry_time,
        route,
        route_time,
        blocked_edges,
        stranded,
        bridges,
        shelter_path,
        shelter_hops,
    ):
        graph = self.graph
        dry_summary = (
            f"{dry_time:.2f} min ({format_route(graph, dry_path)})"
            if dry_path
            else "No route"
        )
        route_summary = (
            f"{route_time:.2f} min ({format_route(graph, route)})"
            if route
            else "No Drivable Path"
        )
        shelter_summary = (
            f"{graph.nodes[shelter_path[-1]].name} ({shelter_hops} hops)"
            if shelter_path
            else "No reachable shelter"
        )
        lines = [
            f"STORM REPORT | Rainfall: {rainfall:.1f} mm",
            f"Query: {graph.nodes[source].name} -> {graph.nodes[target].name}",
            "",
            f"Road Status: {len(blocked_edges)} / {graph.edge_count()} roads blocked",
            f"Dry-Weather Baseline: {dry_summary}",
            f"Storm Ambulance Route: {route_summary}",
            f"Nearest Safe Shelter: {shelter_summary}",
            "",
            f"[BLOCKED] Roads ({len(blocked_edges)}):",
        ]
        if blocked_edges:
            for edge in sorted(
                blocked_edges, key=lambda item: item.water_depth_cm, reverse=True
            ):
                lines.append(
                    f"  {edge.road_name} "
                    f"({graph.nodes[edge.u].name} <-> {graph.nodes[edge.v].name}) "
                    f"| {edge.water_depth_cm:.1f} cm"
                )
        else:
            lines.append("  None")

        lines.extend(["", f"[STRANDED] Zones ({len(stranded)}):"])
        if stranded:
            for node_id in stranded:
                node = graph.nodes[node_id]
                lines.append(f"  {node.name} ({node.zone_type})")
        else:
            lines.append("  None; all zones are reachable from rescue hubs.")

        lines.extend(["", f"[LIFELINE BRIDGE] Alerts ({len(bridges)}):"])
        if bridges:
            for u, v, road_name, depth in sorted(
                bridges, key=lambda item: item[3], reverse=True
            ):
                lines.append(
                    f"  {road_name} ({graph.nodes[u].name} <-> "
                    f"{graph.nodes[v].name}) | {depth:.1f} cm water"
                )
        else:
            lines.append("  None")
        return "\n".join(lines)

    def run_benchmark_and_plots(self):
        self.graph.reset_to_dry()
        try:
            results = run_benchmark(self.graph, sizes=(6, 8, 10, 12, 14))
            try:
                from src.visualizer import (
                    save_multan_flood_map,
                    save_runtime_comparison,
                )
            except ModuleNotFoundError as error:
                if error.name != "matplotlib":
                    raise
                self.show_report(format_benchmark(results))
                self.status_text.set(
                    "Benchmark complete. Install matplotlib to export plots "
                    "and display the flood map."
                )
                return

            dry_graph = copy.deepcopy(self.graph)
            update_graph_for_rainfall(dry_graph, 10.0, self.predictor)
            dry_path, dry_time, _ = dijkstra_rescue_route(dry_graph, 0, 1)

            storm_graph = copy.deepcopy(self.graph)
            update_graph_for_rainfall(storm_graph, 120.0, self.predictor)
            storm_path, storm_time, _ = dijkstra_rescue_route(storm_graph, 0, 1)
            storm_stranded = bfs_stranded_zones(
                storm_graph, storm_graph.get_rescue_hubs()
            )
            storm_bridges = dfs_find_bridges(storm_graph)

            map_path = save_multan_flood_map(
                dry_graph,
                dry_path,
                dry_time,
                storm_graph,
                storm_path,
                storm_time,
                storm_stranded,
                storm_bridges,
                120.0,
                output_path=str(PROJECT_ROOT / "multan_flood_map.png"),
            )
            chart_path = save_runtime_comparison(
                results,
                output_path=str(PROJECT_ROOT / "runtime_comparison.png"),
            )
            self.show_report(
                f"{format_benchmark(results)}\n\n"
                f"Map exported: {map_path}\nChart exported: {chart_path}"
            )
            self.display_map(map_path)
            self.status_text.set("Benchmark complete; both plots were exported.")
        except (ImportError, OSError, ValueError, KeyError) as error:
            self.show_error("Benchmark or plot error", error)
        finally:
            # Keep later dispatches independent from the benchmark's storm snapshots.
            self.graph.reset_to_dry()

    def display_map(self, map_path):
        try:
            image = tk.PhotoImage(master=self.root, file=map_path)
            factor = max(1, math.ceil(image.width() / 700))
            if factor > 1:
                image = image.subsample(factor, factor)
            self.map_image = image
            self.map_label.configure(image=image, text="")
        except tk.TclError as error:
            self.map_image = None
            self.map_label.configure(
                image="",
                text=f"Map exported, but this Tk build could not display it:\n{error}",
            )


def main():
    root = tk.Tk()
    try:
        graph = Graph()
        graph.load_from_csv(str(NODES_CSV), str(EDGES_CSV))
        predictor = FloodPredictor(str(HISTORY_CSV))
    except (OSError, ValueError, KeyError) as error:
        root.withdraw()
        messagebox.showerror("SailabRoute startup error", str(error), parent=root)
        root.destroy()
        return

    DispatchApp(root, graph, predictor)
    root.mainloop()


if __name__ == "__main__":
    main()
