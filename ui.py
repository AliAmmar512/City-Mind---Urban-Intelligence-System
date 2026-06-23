import pygame
import sys
import random
import time
import math

from challenge1 import CityGraph, CityLayoutCSP
from challenge2 import (build_road_network, apply_road_network_to_graph,
                         get_road_network_stats, find_all_nodes_by_type)
from challenge3 import (place_ambulances, evaluate_placement,
                         get_ambulance_coverage, dijkstra, AmbulancePlacementGA)
from challenge4 import (EmergencyRouter, generate_random_flood,
                         pick_random_targets, block_road, is_road_blocked, astar)
from challenge5 import (predict_crime_risk, deploy_police, get_risk_stats)


WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 780
GRID_PANEL_WIDTH = 900
RIGHT_PANEL_WIDTH = WINDOW_WIDTH - GRID_PANEL_WIDTH
GRID_PADDING = 40
FPS = 30

BG_COLOR = (30, 30, 35)
PANEL_BG = (40, 40, 48)
PANEL_BORDER = (70, 70, 80)
TEXT_COLOR = (220, 220, 225)
TEXT_DIM = (150, 150, 160)
ACCENT = (80, 180, 255)
ACCENT_DARK = (50, 120, 180)
SUCCESS_COLOR = (80, 200, 120)
WARNING_COLOR = (255, 200, 60)
DANGER_COLOR = (240, 80, 80)

TYPE_COLORS = {
    "Residential": (76, 175, 80),
    "Hospital": (33, 150, 243),
    "School": (255, 193, 7),
    "Industrial": (198, 40, 40),
    "PowerPlant": (120, 120, 130),
    "AmbulanceDepot": (255, 152, 0),
    None: (60, 60, 65),
}

TYPE_LABELS = {
    "Residential": "R",
    "Hospital": "H",
    "School": "S",
    "Industrial": "I",
    "PowerPlant": "P",
    "AmbulanceDepot": "A",
    None: ".",
}

RISK_COLORS = {
    "High": (220, 50, 50, 140),
    "Medium": (255, 180, 40, 100),
    "Low": (50, 200, 80, 60),
}


class Button:
    def __init__(self, x, y, w, h, text, color=ACCENT, toggle=False):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.base_color = color
        self.color = color
        self.hover = False
        self.active = False
        self.toggle = toggle
        self.enabled = True

    def draw(self, screen, font):
        if not self.enabled:
            col = (60, 60, 65)
        elif self.active and self.toggle:
            col = self.base_color
        elif self.hover:
            col = tuple(min(c + 30, 255) for c in self.base_color)
        else:
            col = tuple(max(c - 40, 0) for c in self.base_color)

        pygame.draw.rect(screen, col, self.rect, border_radius=6)
        pygame.draw.rect(screen, PANEL_BORDER, self.rect, 1, border_radius=6)

        txt = font.render(self.text, True, TEXT_COLOR if self.enabled else TEXT_DIM)
        tx = self.rect.x + (self.rect.w - txt.get_width()) // 2
        ty = self.rect.y + (self.rect.h - txt.get_height()) // 2
        screen.blit(txt, (tx, ty))

    def check_hover(self, pos):
        self.hover = self.rect.collidepoint(pos)
        return self.hover

    def check_click(self, pos):
        if not self.enabled:
            return False
        if self.rect.collidepoint(pos):
            if self.toggle:
                self.active = not self.active
            return True
        return False


class CityMindUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("CityMind — Urban Intelligence System")
        self.clock = pygame.time.Clock()

        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.font_md = pygame.font.SysFont("consolas", 15)
        self.font_lg = pygame.font.SysFont("consolas", 18)
        self.font_title = pygame.font.SysFont("consolas", 22, bold=True)
        self.font_cell = pygame.font.SysFont("consolas", 11, bold=True)

        self.graph = None
        self.road_edges = None
        self.road_set = None
        self.predictions = None
        self.police_nodes = None
        self.ambulance_positions = None
        self.ambulance_coverage = None
        self.router = None
        self.ga = None
        self.tree = None
        self.kmeans = None

        self.initialized = False
        self.sim_running = False
        self.sim_step = 0
        self.sim_max_steps = 20
        self.sim_complete = False
        self.sim_speed = 1.0
        self.last_step_time = 0
        self.step_interval = 1.0
        self.speed_options = [0.5, 1.0, 2.0, 4.0]
        self.speed_idx = 1

        self.show_roads = True
        self.show_ambulance = False
        self.show_heatmap = False
        self.show_clusters = False

        # Flood flash: list of (u, v, frames_remaining)
        self.recent_floods = []

        self.event_log = []
        self.log_scroll = 0

        self.cell_size = 0
        self.grid_offset_x = 0
        self.grid_offset_y = 0

        self.tooltip_text = ""
        self.tooltip_node = -1

        self._create_buttons()

    def _create_buttons(self):
        bx = GRID_PANEL_WIDTH + 20
        bw = RIGHT_PANEL_WIDTH - 40
        bh = 32
        gap = 6

        self.btn_init = Button(bx, 50, bw, bh, "INITIALIZE CITY", SUCCESS_COLOR)
        self.btn_start = Button(bx, 50 + (bh + gap), bw // 2 - 4, bh, "START", ACCENT)
        self.btn_step = Button(bx + bw // 2 + 4, 50 + (bh + gap), bw // 2 - 4, bh, "STEP", ACCENT_DARK)
        self.btn_reset = Button(bx, 50 + 2 * (bh + gap), bw, bh, "RESET", DANGER_COLOR)

        # Speed buttons: half-width row
        sw = (bw - gap * 3) // 4
        sy = 50 + 3 * (bh + gap)
        spd_labels = ["x0.5", "x1", "x2", "x4"]
        self.speed_buttons = []
        for i, lbl in enumerate(spd_labels):
            btn = Button(bx + i * (sw + gap), sy, sw, bh - 4, lbl, (70, 80, 100), toggle=True)
            self.speed_buttons.append(btn)
        self.speed_buttons[1].active = True  # x1 default

        ty = 210
        self.btn_roads = Button(bx, ty, bw, bh, "[1] Road Network", (60, 140, 200), toggle=True)
        self.btn_roads.active = True
        self.btn_ambulance = Button(bx, ty + bh + gap, bw, bh, "[2] Amb Coverage", (200, 120, 40), toggle=True)
        self.btn_heatmap = Button(bx, ty + 2 * (bh + gap), bw, bh, "[3] Crime Heatmap", (180, 50, 50), toggle=True)
        self.btn_clusters = Button(bx, ty + 3 * (bh + gap), bw, bh, "[4] K-Means Clusters", (120, 60, 200), toggle=True)

        self.btn_start.enabled = False
        self.btn_step.enabled = False

        self.all_buttons = [
            self.btn_init, self.btn_start, self.btn_step, self.btn_reset,
            self.btn_roads, self.btn_ambulance, self.btn_heatmap, self.btn_clusters,
        ] + self.speed_buttons

    def log(self, msg):
        entry = f"[Step {self.sim_step:2d}] {msg}"
        self.event_log.append(entry)
        if len(self.event_log) > 200:
            self.event_log = self.event_log[-200:]
        self.log_scroll = max(0, len(self.event_log) - 15)

    def _calc_grid_layout(self):
        n = self.graph.n
        available_w = GRID_PANEL_WIDTH - 2 * GRID_PADDING
        available_h = WINDOW_HEIGHT - 2 * GRID_PADDING
        self.cell_size = min(available_w // n, available_h // n)
        grid_w = self.cell_size * n
        grid_h = self.cell_size * n
        self.grid_offset_x = GRID_PADDING + (available_w - grid_w) // 2
        self.grid_offset_y = GRID_PADDING + (available_h - grid_h) // 2

    def _node_center(self, node):
        r, c = self.graph.node_coords(node)
        x = self.grid_offset_x + c * self.cell_size + self.cell_size // 2
        y = self.grid_offset_y + r * self.cell_size + self.cell_size // 2
        return x, y

    def _node_from_pos(self, mx, my):
        if self.graph is None:
            return -1
        c = (mx - self.grid_offset_x) // self.cell_size
        r = (my - self.grid_offset_y) // self.cell_size
        if 0 <= r < self.graph.n and 0 <= c < self.graph.n:
            return r * self.graph.n + c
        return -1

    def do_initialize(self):
        self.log("Initializing CityMind system...")
        pygame.display.set_caption("CityMind — Initializing...")

        self.graph = CityGraph(n=15)
        self._calc_grid_layout()
        self.log("Created 15x15 grid (225 nodes)")

        self.log("Running Challenge 1: CSP Layout...")
        csp = CityLayoutCSP(self.graph)
        csp.solve(use_min_counts=True)
        stats = csp.get_layout_stats()
        self.log(f"Layout: {stats['type_counts']}")
        self.log(f"Valid: {stats['is_valid']}")

        self._render_frame()
        pygame.display.flip()

        self.log("Running Challenge 2: Road Network (Kruskal's)...")
        self.road_edges = build_road_network(self.graph)
        if self.road_edges:
            self.road_set = apply_road_network_to_graph(self.graph, self.road_edges)
            rs = get_road_network_stats(self.graph, self.road_edges)
            self.log(f"Roads: {rs['total_edges']} edges, cost={rs['total_cost']}")
            self.log(f"Redundancy edges: {rs['redundancy_edges']}")

        self._render_frame()
        pygame.display.flip()

        self.log("Running Challenge 5: Crime Risk (K-Means + DTree)...")
        self.predictions, self.tree, self.kmeans = predict_crime_risk(self.graph)
        self.police_nodes = deploy_police(self.graph, self.predictions)
        risk_stats = get_risk_stats(self.graph, self.predictions)
        self.log(f"Risk: H={risk_stats['High']} M={risk_stats['Medium']} L={risk_stats['Low']}")
        self.log(f"Police deployed: {len(self.police_nodes)} officers")

        self._render_frame()
        pygame.display.flip()

        self.log("Running Challenge 3: Ambulance Placement (GA)...")
        self.ambulance_positions, self.ga = place_ambulances(self.graph)
        self.ambulance_coverage = get_ambulance_coverage(self.graph, self.ambulance_positions)
        max_r, avg_r = evaluate_placement(self.graph, self.ambulance_positions)
        self.log(f"Ambulances at {self.ambulance_positions}")
        self.log(f"Max response: {round(max_r, 2)}, Avg: {round(avg_r, 2)}")

        start = self.ambulance_positions[0]
        targets = pick_random_targets(self.graph, n_targets=3, exclude=start)
        self.router = EmergencyRouter(self.graph)
        self.router.set_mission(start, targets)
        self.log(f"Emergency mission: {len(targets)} targets from node {start}")
        for i, t in enumerate(targets):
            r, c = self.graph.node_coords(t)
            self.log(f"  Target {i+1}: node {t} ({r},{c})")

        self.initialized = True
        self.sim_step = 0
        self.sim_complete = False
        self.btn_start.enabled = True
        self.btn_step.enabled = True
        pygame.display.set_caption("CityMind — Ready")
        self.log("Initialization complete. Press START or STEP.")

    def do_step(self):
        if not self.initialized or self.sim_complete:
            return

        self.sim_step += 1
        self.log(f"--- Step {self.sim_step}/{self.sim_max_steps} ---")

        # Tick down flood flash counters
        self.recent_floods = [(u, v, t - 1) for u, v, t in self.recent_floods if t > 1]

        if self.sim_step % 3 == 0 and random.random() < 0.5:
            floods = generate_random_flood(self.graph, self.road_edges, n_floods=1)
            for u, v in floods:
                self.router.on_road_blocked(u, v)
                r1, c1 = self.graph.node_coords(u)
                r2, c2 = self.graph.node_coords(v)
                self.log(f"FLOOD: road ({r1},{c1})<->({r2},{c2}) blocked")
                self.recent_floods.append((u, v, 6))  # flash for 6 frames

        for _ in range(5):   # 5 moves per sim-step → 100 total over 20 steps
            done = self.router.step()
            if done:
                break

        status = self.router.get_status()
        pos = status["position"]
        r, c = self.graph.node_coords(pos)
        self.log(f"Team@({r},{c}) targets={status['targets_remaining']} cost={status['total_cost']}")

        # GA ambulance re-evaluation when risk weights shift
        if self.sim_step % 5 == 0 and not done:
            old_max, _ = evaluate_placement(self.graph, self.ambulance_positions)
            self.ambulance_coverage = get_ambulance_coverage(self.graph, self.ambulance_positions)
            new_max, _ = evaluate_placement(self.graph, self.ambulance_positions)
            if abs(new_max - old_max) > 2.0:
                self.log(f"Risk shift detected — re-running ambulance GA...")
                self.ambulance_positions, self.ga = place_ambulances(self.graph)
                self.ambulance_coverage = get_ambulance_coverage(self.graph, self.ambulance_positions)
                self.log(f"Ambulances repositioned to {self.ambulance_positions}")

        if done:
            self.sim_complete = True
            self.sim_running = False
            self.log(f"MISSION COMPLETE at step {self.sim_step}! Cost={status['total_cost']}")
            pygame.display.set_caption("CityMind — Mission Complete")
        elif self.sim_step >= self.sim_max_steps:
            self.sim_complete = True
            self.sim_running = False
            self.log(f"Simulation ended. {status['targets_remaining']} targets remaining.")
            pygame.display.set_caption("CityMind — Simulation Ended")

    def do_reset(self):
        self.graph = None
        self.road_edges = None
        self.road_set = None
        self.predictions = None
        self.police_nodes = None
        self.ambulance_positions = None
        self.ambulance_coverage = None
        self.router = None
        self.initialized = False
        self.sim_running = False
        self.sim_step = 0
        self.sim_complete = False
        self.recent_floods = []
        self.event_log = []
        self.log_scroll = 0
        self.btn_start.enabled = False
        self.btn_step.enabled = False
        pygame.display.set_caption("CityMind — Urban Intelligence System")

    def _draw_grid_cells(self):
        n = self.graph.n
        cs = self.cell_size

        # Build recent flood edge set for flash rendering
        flash_edges = set()
        for u, v, _ in self.recent_floods:
            flash_edges.add((min(u, v), max(u, v)))

        CLUSTER_COLORS = [
            (100, 60, 200),   # cluster 0 — purple
            (40, 160, 200),   # cluster 1 — teal
            (200, 130, 40),   # cluster 2 — amber
        ]

        for r in range(n):
            for c in range(n):
                node = r * n + c
                x = self.grid_offset_x + c * cs
                y = self.grid_offset_y + r * cs

                loc_type = self.graph.location_type[node]
                color = TYPE_COLORS.get(loc_type, (60, 60, 65))

                if self.btn_heatmap.active and self.predictions:
                    risk = self.graph.risk_index[node]
                    if risk >= 0.7:
                        color = (200, 50, 50)
                    elif risk >= 0.3:
                        gr = int(200 - risk * 200)
                        color = (220, gr, 40)
                    else:
                        color = (50, 180, 70)
                elif self.btn_clusters.active and self.graph.cluster_id[node] >= 0:
                    cid = self.graph.cluster_id[node]
                    color = CLUSTER_COLORS[cid % 3]

                pygame.draw.rect(self.screen, color, (x + 1, y + 1, cs - 2, cs - 2))

                if not self.btn_heatmap.active and not self.btn_clusters.active:
                    label = TYPE_LABELS.get(loc_type, "?")
                    txt = self.font_cell.render(label, True, (255, 255, 255))
                    tx = x + (cs - txt.get_width()) // 2
                    ty = y + (cs - txt.get_height()) // 2
                    self.screen.blit(txt, (tx, ty))

                pygame.draw.rect(self.screen, (50, 50, 55), (x, y, cs, cs), 1)

    def _draw_roads(self):
        if not self.road_edges or not self.btn_roads.active:
            return

        flash_edges = set()
        for u, v, _ in self.recent_floods:
            flash_edges.add((min(u, v), max(u, v)))

        mst_count = self.graph.total_nodes - 1
        for i, (u, v, cost) in enumerate(self.road_edges):
            x1, y1 = self._node_center(u)
            x2, y2 = self._node_center(v)
            edge_key = (min(u, v), max(u, v))

            if is_road_blocked(self.graph, u, v):
                col = (255, 80, 80) if edge_key in flash_edges else (180, 40, 40)
                pygame.draw.line(self.screen, col, (x1, y1), (x2, y2), 4 if edge_key in flash_edges else 2)
                mx, my = (x1 + x2) // 2, (y1 + y2) // 2
                pygame.draw.line(self.screen, (255, 60, 60), (mx - 5, my - 5), (mx + 5, my + 5), 2)
                pygame.draw.line(self.screen, (255, 60, 60), (mx - 5, my + 5), (mx + 5, my - 5), 2)
            elif i >= mst_count:
                pygame.draw.line(self.screen, (255, 200, 50), (x1, y1), (x2, y2), 2)
            else:
                pygame.draw.line(self.screen, (100, 140, 180), (x1, y1), (x2, y2), 1)

    def _draw_ambulance_coverage(self):
        if not self.btn_ambulance.active or not self.ambulance_coverage:
            return

        cs = self.cell_size
        n = self.graph.n
        amb_colors = [(50, 150, 255, 60), (255, 150, 50, 60), (50, 255, 150, 60)]

        overlay = pygame.Surface((GRID_PANEL_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)

        for r in range(n):
            for c in range(n):
                node = r * n + c
                info = self.ambulance_coverage.get(node)
                if info is None:
                    continue
                amb_idx = info["nearest_ambulance"]
                dist = info["distance"]
                if dist == float("inf") or amb_idx < 0:
                    continue

                alpha = max(20, min(120, int(120 - dist * 8)))
                color = amb_colors[amb_idx % 3]
                color = (color[0], color[1], color[2], alpha)

                x = self.grid_offset_x + c * cs
                y = self.grid_offset_y + r * cs
                s = pygame.Surface((cs - 2, cs - 2), pygame.SRCALPHA)
                s.fill(color)
                overlay.blit(s, (x + 1, y + 1))

        self.screen.blit(overlay, (0, 0))

    def _draw_ambulance_markers(self):
        if not self.ambulance_positions:
            return

        colors = [(30, 120, 255), (255, 120, 30), (30, 220, 120)]
        for i, node in enumerate(self.ambulance_positions):
            cx, cy = self._node_center(node)
            col = colors[i % 3]
            pygame.draw.circle(self.screen, col, (cx, cy), self.cell_size // 3 + 2)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), self.cell_size // 3, 2)
            txt = self.font_cell.render(f"A{i+1}", True, (255, 255, 255))
            self.screen.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

    def _draw_police_markers(self):
        if not self.police_nodes:
            return
        for node in self.police_nodes:
            cx, cy = self._node_center(node)
            size = self.cell_size // 5
            points = []
            for k in range(5):
                angle = math.radians(-90 + k * 72)
                px = cx + int(size * math.cos(angle))
                py = cy + int(size * math.sin(angle))
                points.append((px, py))
                angle2 = math.radians(-90 + k * 72 + 36)
                px2 = cx + int(size * 0.4 * math.cos(angle2))
                py2 = cy + int(size * 0.4 * math.sin(angle2))
                points.append((px2, py2))
            pygame.draw.polygon(self.screen, (255, 215, 0), points)

    def _draw_router_path(self):
        if not self.router:
            return

        status = self.router.get_status()
        path = status.get("current_path", [])
        if len(path) >= 2:
            points = [self._node_center(n) for n in path]
            pygame.draw.lines(self.screen, (255, 255, 100), False, points, 3)

        pos = status.get("position")
        if pos is not None:
            cx, cy = self._node_center(pos)
            pygame.draw.circle(self.screen, (255, 50, 50), (cx, cy), self.cell_size // 3 + 3)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), self.cell_size // 3 + 1, 2)
            txt = self.font_cell.render("+", True, (255, 255, 255))
            self.screen.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

        for i in range(self.router.current_target_idx, len(self.router.targets)):
            t = self.router.targets[i]
            cx, cy = self._node_center(t)
            pygame.draw.rect(self.screen, (255, 80, 80),
                             (cx - self.cell_size // 4, cy - self.cell_size // 4,
                              self.cell_size // 2, self.cell_size // 2), 2)
            num = str(i + 1)
            txt = self.font_cell.render(num, True, (255, 100, 100))
            self.screen.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

    def _draw_mission_complete(self):
        """Semi-transparent overlay shown when mission completes."""
        if not self.sim_complete:
            return
        if not self.router:
            return
        overlay = pygame.Surface((GRID_PANEL_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 100))
        self.screen.blit(overlay, (0, 0))

        status = self.router.get_status()
        if self.router.completed:
            headline = "MISSION COMPLETE!"
            hcol = SUCCESS_COLOR
        else:
            headline = "SIMULATION ENDED"
            hcol = WARNING_COLOR

        lines = [
            headline,
            f"Steps taken: {self.sim_step}",
            f"Total cost:  {status['total_cost']}",
            f"Targets:     {status['targets_total'] - status['targets_remaining']}/{status['targets_total']}",
            f"Floods:      {status['blocked_roads']}",
        ]
        box_w, box_h = 340, 170
        bx = (GRID_PANEL_WIDTH - box_w) // 2
        by = (WINDOW_HEIGHT - box_h) // 2
        pygame.draw.rect(self.screen, (30, 35, 45), (bx, by, box_w, box_h), border_radius=12)
        pygame.draw.rect(self.screen, hcol, (bx, by, box_w, box_h), 2, border_radius=12)
        htxt = self.font_title.render(headline, True, hcol)
        self.screen.blit(htxt, (bx + (box_w - htxt.get_width()) // 2, by + 14))
        for i, line in enumerate(lines[1:], 1):
            t = self.font_md.render(line, True, TEXT_COLOR)
            self.screen.blit(t, (bx + 24, by + 14 + i * 28))

    def _draw_shortcut_legend(self):
        shortcuts = "Space:Start/Pause  N:Step  R:Reset  I:Init  1-4:Overlays"
        txt = self.font_sm.render(shortcuts, True, (90, 90, 100))
        self.screen.blit(txt, (GRID_PANEL_WIDTH + 10, WINDOW_HEIGHT - 18))

    def _draw_right_panel(self):
        px = GRID_PANEL_WIDTH
        pygame.draw.rect(self.screen, PANEL_BG, (px, 0, RIGHT_PANEL_WIDTH, WINDOW_HEIGHT))
        pygame.draw.line(self.screen, PANEL_BORDER, (px, 0), (px, WINDOW_HEIGHT), 2)

        title = self.font_title.render("CityMind", True, ACCENT)
        self.screen.blit(title, (px + 20, 14))
        sub = self.font_sm.render("Urban Intelligence System", True, TEXT_DIM)
        self.screen.blit(sub, (px + 20, 36))

        for btn in self.all_buttons:
            btn.draw(self.screen, self.font_md)

        # Speed label
        spd_lbl = self.font_sm.render("Sim Speed:", True, TEXT_DIM)
        bx = GRID_PANEL_WIDTH + 20
        bh, gap = 32, 6
        self.screen.blit(spd_lbl, (bx, 50 + 3 * (bh + gap) - 14))

        sy = 354
        pygame.draw.line(self.screen, PANEL_BORDER, (px + 10, sy), (px + RIGHT_PANEL_WIDTH - 10, sy))
        self._draw_stats(px + 20, sy + 8)

        log_y = 558
        pygame.draw.line(self.screen, PANEL_BORDER, (px + 10, log_y - 5),
                         (px + RIGHT_PANEL_WIDTH - 10, log_y - 5))
        header = self.font_md.render("Event Log", True, ACCENT)
        self.screen.blit(header, (px + 20, log_y))
        self._draw_event_log(px + 15, log_y + 20)
        self._draw_shortcut_legend()

    def _draw_stats(self, x, y):
        lines = []
        if self.initialized:
            lines.append(f"Grid: {self.graph.n}x{self.graph.n} ({self.graph.total_nodes} nodes)")
            lines.append(f"Sim Step: {self.sim_step}/{self.sim_max_steps}")

            if self.road_edges:
                rs = get_road_network_stats(self.graph, self.road_edges)
                lines.append(f"Road cost: {rs['total_cost']}")
                lines.append(f"Road edges: {rs['total_edges']}")

            if self.predictions:
                risk = get_risk_stats(self.graph, self.predictions)
                lines.append(f"Risk H/M/L: {risk['High']}/{risk['Medium']}/{risk['Low']}")

            if self.ambulance_positions:
                max_r, avg_r = evaluate_placement(self.graph, self.ambulance_positions)
                lines.append(f"Amb max resp: {round(max_r, 2)}")
                lines.append(f"Amb avg resp: {round(avg_r, 2)}")

            if self.router:
                status = self.router.get_status()
                lines.append(f"Targets left: {status['targets_remaining']}/{status['targets_total']}")
                lines.append(f"Travel cost: {status['total_cost']}")
                lines.append(f"Roads blocked: {status['blocked_roads']}")

            if self.police_nodes:
                lines.append(f"Police: {len(self.police_nodes)} deployed")

            if self.sim_complete:
                lines.append("")
                if self.router and self.router.completed:
                    lines.append("STATUS: MISSION COMPLETE")
                else:
                    lines.append("STATUS: SIMULATION ENDED")
        else:
            lines.append("Press INITIALIZE to begin")
            lines.append("")
            lines.append("This will run:")
            lines.append("  1. CSP Layout (Ch1)")
            lines.append("  2. Kruskal's Roads (Ch2)")
            lines.append("  3. K-Means + DTree (Ch5)")
            lines.append("  4. GA Ambulances (Ch3)")
            lines.append("  5. A* Router (Ch4)")

        for i, line in enumerate(lines):
            if "COMPLETE" in line:
                col = SUCCESS_COLOR
            elif "ENDED" in line:
                col = WARNING_COLOR
            elif "FLOOD" in line:
                col = DANGER_COLOR
            else:
                col = TEXT_DIM
            txt = self.font_sm.render(line, True, col)
            self.screen.blit(txt, (x, y + i * 18))

    def _draw_event_log(self, x, y):
        max_lines = 15
        visible = self.event_log[self.log_scroll:self.log_scroll + max_lines]
        log_w = RIGHT_PANEL_WIDTH - 30
        clip = pygame.Rect(x, y, log_w, max_lines * 16)
        self.screen.set_clip(clip)

        for i, entry in enumerate(visible):
            if "FLOOD" in entry or "blocked" in entry:
                col = DANGER_COLOR
            elif "COMPLETE" in entry:
                col = SUCCESS_COLOR
            elif "MISSION" in entry or "repositioned" in entry:
                col = WARNING_COLOR
            elif "---" in entry:
                col = ACCENT
            else:
                col = TEXT_DIM
            # Fit text into available width dynamically
            max_chars = log_w // self.font_sm.size("A")[0]
            display = entry[:max_chars]
            txt = self.font_sm.render(display, True, col)
            self.screen.blit(txt, (x, y + i * 16))

        self.screen.set_clip(None)

        total = len(self.event_log)
        if total > max_lines:
            bar_h = max(20, int(max_lines / total * (max_lines * 16)))
            bar_y = y + int(self.log_scroll / max(1, total) * (max_lines * 16))
            bx = GRID_PANEL_WIDTH + RIGHT_PANEL_WIDTH - 12
            pygame.draw.rect(self.screen, (80, 80, 90), (bx, bar_y, 6, bar_h), border_radius=3)

    def _draw_tooltip(self, mx, my):
        node = self._node_from_pos(mx, my)
        if node < 0 or not self.initialized:
            return

        r, c = self.graph.node_coords(node)
        lt = self.graph.location_type[node] or "Empty"
        pop = self.graph.population_density[node]
        risk = round(self.graph.risk_index[node], 2)

        lines = [
            f"Node {node} ({r},{c})",
            f"Type: {lt}",
            f"Pop: {pop}",
            f"Risk: {risk}",
        ]

        if self.graph.cluster_id[node] >= 0:
            lines.append(f"Cluster: {self.graph.cluster_id[node]}")

        if self.ambulance_coverage and node in self.ambulance_coverage:
            info = self.ambulance_coverage[node]
            d = round(info["distance"], 2) if info["distance"] != float("inf") else "N/A"
            lines.append(f"Amb dist: {d}")

        if self.predictions:
            lines.append(f"Crime: {self.predictions[node]}")

        tw = max(self.font_sm.size(l)[0] for l in lines) + 16
        th = len(lines) * 16 + 10
        tx = min(mx + 15, GRID_PANEL_WIDTH - tw - 5)
        ty = min(my + 15, WINDOW_HEIGHT - th - 5)

        s = pygame.Surface((tw, th), pygame.SRCALPHA)
        s.fill((30, 30, 38, 220))
        self.screen.blit(s, (tx, ty))
        pygame.draw.rect(self.screen, PANEL_BORDER, (tx, ty, tw, th), 1)

        for i, line in enumerate(lines):
            txt = self.font_sm.render(line, True, TEXT_COLOR)
            self.screen.blit(txt, (tx + 8, ty + 5 + i * 16))

    def _draw_legend(self):
        lx = GRID_PADDING
        ly = WINDOW_HEIGHT - 28
        items = [
            ("R", TYPE_COLORS["Residential"]),
            ("H", TYPE_COLORS["Hospital"]),
            ("S", TYPE_COLORS["School"]),
            ("I", TYPE_COLORS["Industrial"]),
            ("P", TYPE_COLORS["PowerPlant"]),
            ("A", TYPE_COLORS["AmbulanceDepot"]),
        ]
        for label, color in items:
            pygame.draw.rect(self.screen, color, (lx, ly, 14, 14))
            txt = self.font_sm.render(f" {label}", True, TEXT_DIM)
            self.screen.blit(txt, (lx + 16, ly))
            lx += 55

    def _render_frame(self):
        self.screen.fill(BG_COLOR)

        if self.initialized and self.graph:
            self._draw_grid_cells()
            self._draw_roads()
            self._draw_ambulance_coverage()
            self._draw_police_markers()
            self._draw_ambulance_markers()
            self._draw_router_path()
            self._draw_legend()
            if self.sim_complete:
                self._draw_mission_complete()

        self._draw_right_panel()

        mx, my = pygame.mouse.get_pos()
        if self.initialized:
            self._draw_tooltip(mx, my)

    def run(self):
        running = True
        while running:
            mx, my = pygame.mouse.get_pos()
            for btn in self.all_buttons:
                btn.check_hover((mx, my))

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        if self.btn_init.check_click(event.pos):
                            self.do_initialize()

                        elif self.btn_start.check_click(event.pos):
                            if self.initialized and not self.sim_complete:
                                self.sim_running = not self.sim_running
                                self.btn_start.text = "PAUSE" if self.sim_running else "START"
                                if self.sim_running:
                                    self.last_step_time = time.time()

                        elif self.btn_step.check_click(event.pos):
                            if self.initialized and not self.sim_complete:
                                self.sim_running = False
                                self.btn_start.text = "START"
                                self.do_step()

                        elif self.btn_reset.check_click(event.pos):
                            self.do_reset()

                        else:
                            self.btn_roads.check_click(event.pos)
                            self.btn_ambulance.check_click(event.pos)
                            self.btn_heatmap.check_click(event.pos)
                            self.btn_clusters.check_click(event.pos)
                            # Speed button clicks
                            for i, sbtn in enumerate(self.speed_buttons):
                                if sbtn.check_click(event.pos):
                                    # Deactivate others
                                    for j, ob in enumerate(self.speed_buttons):
                                        ob.active = (j == i)
                                    self.speed_idx = i
                                    self.step_interval = 1.0 / self.speed_options[i]

                    elif event.button == 4:
                        self.log_scroll = max(0, self.log_scroll - 2)
                    elif event.button == 5:
                        max_scroll = max(0, len(self.event_log) - 14)
                        self.log_scroll = min(max_scroll, self.log_scroll + 2)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        if self.initialized and not self.sim_complete:
                            self.sim_running = not self.sim_running
                            self.btn_start.text = "PAUSE" if self.sim_running else "START"
                    elif event.key == pygame.K_n:
                        if self.initialized and not self.sim_complete:
                            self.do_step()
                    elif event.key == pygame.K_r:
                        self.do_reset()
                    elif event.key == pygame.K_i:
                        if not self.initialized:
                            self.do_initialize()
                    elif event.key == pygame.K_1:
                        self.btn_roads.active = not self.btn_roads.active
                    elif event.key == pygame.K_2:
                        self.btn_ambulance.active = not self.btn_ambulance.active
                    elif event.key == pygame.K_3:
                        self.btn_heatmap.active = not self.btn_heatmap.active
                    elif event.key == pygame.K_4:
                        self.btn_clusters.active = not self.btn_clusters.active

            if self.sim_running and not self.sim_complete:
                now = time.time()
                if now - self.last_step_time >= self.step_interval:
                    self.do_step()
                    self.last_step_time = now

            self._render_frame()
            pygame.display.flip()
            self.clock.tick(FPS)

        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    ui = CityMindUI()
    ui.run()