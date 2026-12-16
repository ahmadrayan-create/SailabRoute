# SailabRoute — AI Urban Monsoon & Flood Rescue Router

**Student:** Ahmad Rayan Qasim (Reg: 243557)  
**Course:** CS 332 — Design & Analysis of Algorithms (DAA)  
**Campus:** Air University Multan Campus  

## Overview
SailabRoute models 25 Multan intersections, hospitals, underpasses, flyovers, and shelters connected by 45 bidirectional roads as a weighted graph $G = (V, E)$. A lightweight Logistic Regression weather layer updates road travel times and closes flooded segments ($\ge 35.0\text{ cm}$ water depth), while four pure-Python DAA algorithms handle emergency dispatch without `networkx` or `heapq`:

- **Dijkstra's Algorithm + Custom Binary Min-Heap** — $O((V + E)\log V)$ fastest safe ambulance detour
- **Multi-Source BFS & Nearest-Shelter BFS** — $O(V + E)$ stranded neighborhood and shelter-hop detection
- **Tarjan's DFS Bridge Detection** — $O(V + E)$ critical lifeline road identification for WASA dewatering pumps
- **Brute-Force All-Simple-Paths DFS** — $O((V - 1)!)$ baseline for CLO3 empirical complexity benchmarking

## Setup
Install Python 3.9+ and `matplotlib` (plus optional `scikit-learn`; if absent, `src/flood_ai.py` automatically falls back to the pure-Python sigmoid formula):


```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (source .venv/bin/activate on Linux/macOS)
pip install matplotlib
pip install scikit-learn        # optional, only needed for menu option 4
```

## Run

```bash
python main.py       # terminal dispatch console (live classroom demo)
python ui_app.py     # optional Tkinter desktop window with the same engine
```

### Dispatch menu
1. **Run Preset Scenarios** — replays the 10 mm / 65 mm / 120 mm storms used in the report.
2. **Custom Rainfall & Route Query** — any rainfall 0–500 mm between any two of the 25 landmarks.
3. **Run Complexity Benchmark & Export Plots** — CLO3 table for V = 6, 8, 10, 12, 14 and writes
   `multan_flood_map.png` and `runtime_comparison.png` into the project folder.
4. **Validate AI Flood Model** — compares the closed-form sigmoid against a scikit-learn
   `LogisticRegression` trained on `data/monsoon_history.csv` (needs scikit-learn installed).
5. **Exit**

## AI flood engine
`src/flood_ai.py` runs the blueprint logistic model in closed form by default
(`USE_TRAINED_SKLEARN = False`), so the demo is deterministic and never depends on an external
ML install:

```
z   = -5.2 + 0.055·rainfall_mm + 0.42·(125 − elevation) + 0.48·(6 − drain_score) + 1.85·is_underpass
p_e = 1 / (1 + e^(−z))                d_e = p_e × 65.0 cm
d_e ≥ 35.0 cm  →  road blocked (w = ∞)
d_e <  35.0 cm →  w(e) = base_time_min × (1.0 + 1.5 × p_e)
```

Setting `USE_TRAINED_SKLEARN = True` swaps in the trained model instead. Menu option 4 shows that
both engines agree on 100% of the blocked/open road decisions at 65 mm rainfall.

## Project files
```
data/nodes.csv              25 Multan landmarks
data/edges.csv              45 bidirectional roads
data/monsoon_history.csv    80 historical monsoon records
src/graph.py                Adjacency-list Graph + custom Binary MinHeap
src/flood_ai.py             Logistic flood predictor + edge-weight updater
src/algorithms.py           BFS, Tarjan DFS bridges, Dijkstra, Brute-Force DFS
src/benchmark.py            Dijkstra vs Brute-Force timing harness
src/visualizer.py           Flood map and runtime charts (matplotlib)
main.py                     Interactive CLI dispatch console
ui_app.py                   Tkinter desktop UI
```

**Student:** Ahmad Rayan Qasim (243557) · Air University Multan Campus · CS 332, Fall 2026
