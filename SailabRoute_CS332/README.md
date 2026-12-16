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
