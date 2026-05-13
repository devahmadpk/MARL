from environment import Environment
from graph_builder import build_graph, graph_to_viz
from gnn_model import SwarmGNN, run_inference
import numpy as np
import torch

"""Runtime orchestrator that binds environment stepping, GNN inference, and dashboard payloads."""

class Coordinator:
    def __init__(self, load_weights=True):
        self.env   = Environment()
        self.model = SwarmGNN()
        if load_weights:
            self._load_weights()
        else:
            print("[INFO] Using untrained (random) weights")
        self.last_gnn_result = {}
        self.log = []

    def _load_weights(self):
        import os
        paths = [
            'checkpoints/best_model.pt',
            'checkpoints/final_model.pt',
        ]
        for path in paths:
            if os.path.exists(path):
                ckpt = torch.load(path, map_location='cpu')
                self.model.load_state_dict(ckpt['gnn_state'])
                print(f"[INFO] Loaded trained weights from {path}")
                return
        print("[INFO] No trained weights found — using random init")

    def tick(self):
        # One tick = graph build -> inference -> physics update -> alerts -> payload serialization.
        data, id_to_idx, drones = build_graph(self.env)
        gnn_result = run_inference(self.model, data, id_to_idx, drones)
        self.last_gnn_result = gnn_result
        self.env.step(gnn_result['actions'])
        self._check_anomalies(drones)
        self._check_dropout(drones)
        return self._build_payload(data, id_to_idx, drones, gnn_result)

    def _check_anomalies(self, drones):
        for d in drones:
            if d.anomaly_score > 0.7 and d.role != 'mothership':
                msg = f"[ALERT] Drone {d.id} anomaly score {d.anomaly_score:.2f}"
                if not self.log or self.log[-1]['text'] != msg:
                    self._log(msg, level='danger')

    def _check_dropout(self, drones):
        for d in drones:
            if d.comm_dropout:
                msg = f"[WARN] Drone {d.id} comm link severed"
                if not self.log or self.log[-1]['text'] != msg:
                    self._log(msg, level='warning')

    def _log(self, text, level='info'):
        self.log.append({'text': text, 'level': level})
        if len(self.log) > 100:
            self.log.pop(0)

    def _build_payload(self, data, id_to_idx, drones, gnn_result):
        env_state  = self.env.get_state()
        graph_viz  = graph_to_viz(data, id_to_idx, drones)
        from reward import compute_metrics
        m = compute_metrics(self.env)
        n_children = max(m.get('n_children', 1), 1)
        cohesion_score = max(0, 1 - m.get('mean_cohesion_dist', 300) / 300)
        # Density proxy gives a cheap real-time estimate of communication robustness.
        connectivity_score = data.edge_index.shape[1] / max(data.x.shape[0] * (data.x.shape[0]-1), 1)
        health = float((cohesion_score + connectivity_score) / 2)

        # Graph-level metrics
        n_edges    = data.edge_index.shape[1]
        n_nodes    = data.x.shape[0]
        density    = n_edges / max(n_nodes * (n_nodes - 1), 1)
        avg_anomaly = float(np.mean([d.anomaly_score for d in drones]))

        return {
            'graph':        graph_viz,
            'env':          env_state,
            'metrics': {
                'swarm_health':  round(health * 100, 1),
                'graph_density': round(density * 100, 1),
                'edge_count':    n_edges,
                'node_count':    n_nodes,
                'avg_anomaly':   round(avg_anomaly * 100, 1),
            },
            'edge_priorities': gnn_result['edge_priorities'],
            'log':             list(self.log[-20:]),
            'step':            self.env.step_count,
        }

    # ── Commands from dashboard ──────────────────────────────────────

    def set_mode(self, mode):
        if mode in ('flocking', 'pursuit', 'search'):
            self.env.mission_mode = mode
            self._log(f"[CMD] Mission mode → {mode.upper()}")

    def set_target(self, x, y):
        self.env.mission_target = np.array([x, y], dtype=float)
        self._log(f"[CMD] Target set → ({int(x)}, {int(y)})")

    def add_drone(self, role='child'):
        drone_id = self.env.add_drone(role)
        self._log(f"[CMD] Drone {drone_id} ({role}) joined swarm")
        return drone_id

    def add_rogue(self):
        drone_id = self.env.add_rogue()
        self._log(f"[ALERT] Rogue drone {drone_id} detected in AO")
        return drone_id

    def toggle_dropout(self, drone_id):
        self.env.toggle_dropout(drone_id)
        self._log(f"[CMD] Comm dropout toggled for drone {drone_id}")

    def send_message(self, content):
        self.env.broadcast_from_mothership(content)
        self._log(f"[MSG] Mothership → all: {content}")

    def get_log(self):
        return list(self.log)