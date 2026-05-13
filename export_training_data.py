import torch
import numpy as np
import json
import csv
import os
from environment import Environment
from graph_builder import build_graph
from gnn_model import SwarmGNN, run_inference
from reward import compute_rewards, compute_metrics

"""Dataset export utility that records step-level trajectories and episode summaries."""

EXPORT_EPISODES = 20
STEPS_PER_EP    = 200
OUT_DIR         = 'training_data'
os.makedirs(OUT_DIR, exist_ok=True)

def load_model():
    model = SwarmGNN()
    for path in ['checkpoints/best_model.pt', 'checkpoints/final_model.pt']:
        if os.path.exists(path):
            ckpt = torch.load(path, map_location='cpu')
            model.load_state_dict(ckpt['gnn_state'])
            print(f"Loaded: {path}")
            break
    model.eval()
    return model

def export():
    model = load_model()

    # ── 1. Step-level CSV ─────────────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, 'episode_steps.csv')
    csv_file  = open(csv_path, 'w', newline='')
    writer    = csv.writer(csv_file)
    writer.writerow([
        'episode', 'step',
        'drone_id', 'role',
        'pos_x', 'pos_y',
        'vel_x', 'vel_y',
        'anomaly_score',
        'n_neighbors',
        'individual_reward',
        'global_reward',
        'cohesion_dist',
        'rogue_detected',
        'comm_dropout',
    ])

    # ── 2. Episode-level summary JSON ─────────────────────────────────
    episode_summaries = []

    # ── 3. Graph snapshots ────────────────────────────────────────────
    graph_snapshots = []

    print(f"Exporting {EXPORT_EPISODES} episodes × {STEPS_PER_EP} steps...")

    for ep in range(EXPORT_EPISODES):
        env = Environment()

        # Mix scenarios so exported data includes both nominal and stress-test behavior.
        if ep % 3 == 0:
            env.add_rogue()
        if ep % 5 == 0 and ep > 0:
            children = [d for d in env.drones if d.role == 'child']
            if children:
                victim = np.random.choice([d.id for d in children])
                env.toggle_dropout(victim)

        ep_data = {
            'episode':        ep,
            'scenario':       'rogue' if ep % 3 == 0 else 'normal',
            'dropout':        ep % 5 == 0 and ep > 0,
            'steps':          [],
            'total_reward':   0.0,
            'final_cohesion': 0.0,
            'detection_rate': 0.0,
            'avg_health':     0.0,
        }

        detections = []
        health_vals = []

        for step in range(STEPS_PER_EP):
            data, id_to_idx, drones = build_graph(env)
            result  = run_inference(model, data, id_to_idx, drones)
            actions = result['actions']

            env.step(actions)

            ind_rewards, global_reward = compute_rewards(env)
            metrics = compute_metrics(env)

            rogue_detected = metrics.get('rogue_detected', False)
            detections.append(1.0 if rogue_detected else 0.0)

            n_edges  = data.edge_index.shape[1]
            n_nodes  = max(data.x.shape[0], 1)
            health   = min(1.0, n_edges / (n_nodes * (n_nodes - 1) + 1))
            health_vals.append(health)

            # Write CSV rows per drone
            for drone in drones:
                neighbors = env.get_neighbors(drone)
                writer.writerow([
                    ep, step,
                    drone.id,
                    drone.role,
                    round(drone.position[0], 2),
                    round(drone.position[1], 2),
                    round(drone.velocity[0], 2),
                    round(drone.velocity[1], 2),
                    round(drone.anomaly_score, 4),
                    len(neighbors),
                    round(ind_rewards.get(drone.id, 0.0), 4),
                    round(global_reward, 4),
                    round(metrics.get('mean_cohesion_dist', 0), 2),
                    rogue_detected,
                    drone.comm_dropout,
                ])

            # Keep sparse graph checkpoints for structure visualization without storing every step.
            # Graph snapshot every 50 steps
            if step % 50 == 0:
                nodes_snap = [{
                    'id':       d.id,
                    'role':     d.role,
                    'position': d.position.tolist(),
                    'anomaly':  round(d.anomaly_score, 4),
                } for d in drones]

                edges_snap = []
                if data.edge_index.shape[1] > 0:
                    for s, t in data.edge_index.t().tolist():
                        edges_snap.append({'src': s, 'dst': t})

                graph_snapshots.append({
                    'episode': ep,
                    'step':    step,
                    'nodes':   nodes_snap,
                    'edges':   edges_snap,
                    'n_nodes': n_nodes,
                    'n_edges': n_edges,
                })

            ep_data['total_reward']  += global_reward
            ep_data['steps'].append({
                'step':            step,
                'global_reward':   round(global_reward, 4),
                'cohesion':        round(metrics.get('mean_cohesion_dist', 0), 2),
                'rogue_detected':  rogue_detected,
                'n_edges':         n_edges,
                'n_nodes':         n_nodes,
            })

        ep_data['final_cohesion'] = metrics.get('mean_cohesion_dist', 0)
        ep_data['detection_rate'] = float(np.mean(detections))
        ep_data['avg_health']     = float(np.mean(health_vals))
        episode_summaries.append({k: v for k, v in ep_data.items() if k != 'steps'})

        print(f"  Ep {ep:2d} | Reward: {ep_data['total_reward']:8.3f} | "
              f"Detection: {ep_data['detection_rate']:.2f} | "
              f"Cohesion: {ep_data['final_cohesion']:.1f}px")

    csv_file.close()

    # Save episode summaries
    with open(os.path.join(OUT_DIR, 'episode_summaries.json'), 'w') as f:
        json.dump(episode_summaries, f, indent=2)

    # Save graph snapshots
    with open(os.path.join(OUT_DIR, 'graph_snapshots.json'), 'w') as f:
        json.dump(graph_snapshots, f, indent=2)

    # Save dataset metadata
    metadata = {
        'description': 'MARL training data for GNN-based drone swarm coordination',
        'model':        'QMIX-GNN (AttentionEdgeConv, 2-layer GraphSAGE)',
        'algorithm':    'QMIX with supervised anomaly detection loss',
        'environment':  'Custom 2D drone swarm (600x600)',
        'n_episodes':   EXPORT_EPISODES,
        'steps_per_ep': STEPS_PER_EP,
        'total_steps':  EXPORT_EPISODES * STEPS_PER_EP,
        'agent_roles':  ['mothership', 'child', 'rogue'],
        'node_features': [
            'pos_x (normalized)',
            'pos_y (normalized)',
            'vel_x (normalized)',
            'vel_y (normalized)',
            'is_mothership',
            'is_child',
            'is_rogue',
            'comm_dropout',
        ],
        'edge_features': [
            'rel_pos_x',
            'rel_pos_y',
            'rel_vel_x',
            'rel_vel_y',
            'distance (normalized)',
            'is_mothership_edge',
        ],
        'reward_components': [
            'cohesion (weight=2.0)',
            'separation (weight=1.5)',
            'alignment (weight=1.0)',
            'rogue_detection (weight=3.0)',
            'connectivity (weight=1.0)',
            'boundary_penalty (weight=-2.0)',
        ],
        'gnn_predictions': {
            'node_level':  'velocity adjustment [ax, ay]',
            'edge_level':  'communication priority score [0,1]',
            'graph_level': 'swarm health score [0,1]',
            'anomaly':     'per-node adversarial detection score [0,1]',
        },
        'training_config': {
            'episodes':       3000,
            'gamma':          0.99,
            'lr':             0.0003,
            'batch_size':     32,
            'replay_buffer':  10000,
            'target_update':  20,
            'epsilon_start':  1.0,
            'epsilon_end':    0.05,
            'epsilon_decay':  0.995,
        },
        'files': {
            'episode_steps.csv':      'Per-drone per-step data — positions, velocities, rewards, anomaly scores',
            'episode_summaries.json': 'Per-episode aggregated metrics',
            'graph_snapshots.json':   'Graph structure snapshots every 50 steps',
            'metadata.json':          'Dataset description and model configuration',
        }
    }

    with open(os.path.join(OUT_DIR, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    # Print summary
    total_rows = EXPORT_EPISODES * STEPS_PER_EP * 7  # ~7 drones avg
    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    print(f"Output directory:  training_data/")
    print(f"episode_steps.csv: ~{total_rows} rows")
    print(f"episode_summaries.json: {EXPORT_EPISODES} episodes")
    print(f"graph_snapshots.json:   {EXPORT_EPISODES * (STEPS_PER_EP//50)} snapshots")
    print(f"metadata.json:     full model + dataset description")
    print("=" * 60)

if __name__ == '__main__':
    export()