# 🏙️ CityMind — Urban Intelligence Simulation

> A multi-algorithm AI system that plans, builds, and manages a living city in real time.

![CityMind Dashboard](screenshots/demo.png)

CityMind is a full AI simulation built in Python where 5 classical algorithms work together to solve real urban planning challenges — all visualized live in an interactive Pygame dashboard.

---

## 🧠 Algorithms at Work

| # | Challenge | Algorithm | What It Solves |
|---|-----------|-----------|----------------|
| 1 | City Layout Planning | CSP + Backtracking + AC-3 + MRV | Places zones on a 15×15 grid while satisfying hard constraints (e.g. no Industrial next to Schools) |
| 2 | Road Network | Kruskal's MST + Union-Find | Builds the minimum-cost road network connecting all city zones |
| 3 | Ambulance Placement | Genetic Algorithm + Dijkstra | Optimally positions ambulances to minimize worst-case response distance |
| 4 | Emergency Routing | A\* Search | Routes ambulances to targets in real time, rerouting dynamically around flood-blocked roads |
| 5 | Crime Prediction | K-Means Clustering + Decision Tree | Classifies every node as High/Medium/Low risk and deploys police accordingly |

All 5 systems run simultaneously and interact — ambulances reroute when floods hit, police deploy based on predicted crime clusters, and the GA re-optimizes ambulance positions if the risk landscape shifts.

---

## 🖥️ Live Dashboard Features

- **15×15 city grid** with 6 zone types: Residential, Hospital, School, Industrial, Power Plant, Ambulance Depot
- **Road network overlay** — MST edges (blue) + redundancy edges (yellow) + blocked roads (red ✕)
- **Crime heatmap** — per-node risk index visualized as a color gradient
- **K-Means cluster overlay** — 3 crime clusters shown in distinct colors
- **Ambulance coverage zones** — color-coded radius per ambulance
- **Live A\* path** — yellow line showing current emergency route
- **Dynamic flood events** — random roads blocked mid-simulation, triggering reroutes
- **Node tooltip** — hover any cell to see type, population, risk, cluster, ambulance distance, crime prediction
- **Event log** — real-time scrollable log of every simulation event
- **Variable sim speed** — x0.5 / x1 / x2 / x4
- **Keyboard shortcuts** — `Space` start/pause, `N` step, `R` reset, `1-4` toggle overlays

---

## 🚀 Getting Started

**Requirements:** Python 3.10–3.13 (pygame does not yet support 3.14)

```bash
git clone https://github.com/AliAmmar512/citymind
cd citymind
pip install -r requirements.txt
```

**Run with GUI (recommended):**
```bash
python ui.py
```

**Run headless (terminal output only):**
```bash
python main.py
```

**Controls:**

| Key / Button | Action |
|---|---|
| `INITIALIZE CITY` | Runs all 5 AI algorithms and sets up the simulation |
| `START` / `Space` | Start or pause auto-simulation |
| `STEP` / `N` | Advance one step manually |
| `RESET` / `R` | Clear everything and start fresh |
| `1` | Toggle road network overlay |
| `2` | Toggle ambulance coverage zones |
| `3` | Toggle crime heatmap |
| `4` | Toggle K-Means cluster view |

---

## 📁 Project Structure

```
citymind/
├── ui.py            # Pygame GUI dashboard (main entry point)
├── main.py          # Headless terminal simulation runner
├── challenge1.py    # CSP city layout — Backtracking + AC-3 + MRV + Min-Conflicts
├── challenge2.py    # Road network — Kruskal's MST + Union-Find
├── challenge3.py    # Ambulance placement — Genetic Algorithm + Dijkstra
├── challenge4.py    # Emergency routing — A* Search with dynamic rerouting
├── challenge5.py    # Crime prediction — K-Means + Decision Tree
└── requirements.txt
```

---

## 📊 Sample Simulation Output

```
Grid: 15x15 (225 nodes)
Road edges: 234  |  Road cost: 187.2  |  Redundancy edges: 10
Risk H/M/L: 97/91/37
Police deployed: 10 officers
Ambulances at [154, 164, ...]  |  Max response: 10.62  |  Avg: 5.77
Emergency mission: 3 targets from node 154
[Step 3] FLOOD: road (2,4)<->(3,4) blocked — rerouting via A*...
[Step 20] MISSION COMPLETE. Total cost: 38
```

---

## ⚙️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10--3.13-blue?logo=python)
![Pygame](https://img.shields.io/badge/Pygame-2.5+-green?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-yellow?logo=numpy)

---

## 👨‍💻 Author

**Ali Ammar** — CS Student @ FAST-NUCES Islamabad  
GitHub: [@AliAmmar512](https://github.com/AliAmmar512)