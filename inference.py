import torch
import numpy as np
from environment import Environment
from graph_builder import build_graph
from gnn_model import SwarmGNN, run_inference
from reward import compute_metrics

"""Quick sanity-check script: runs a short simulation and prints one GNN inference snapshot."""

def run_single_inference(spawn_rogue=True):
    # Load trained model
    model = SwarmGNN()
    ckpt  = torch.load('checkpoints/best_model.pt', map_location='cpu')
    model.load_state_dict(ckpt['gnn_state'])
    model.eval()
    print(f"Model loaded from checkpoint (episode {ckpt['episode']})")
    print(f"Best reward during training: {ckpt['reward']:.3f}\n")

    # Setup environment
    env = Environment()
    if spawn_rogue:
        env.add_rogue()
        print("Rogue drone spawned\n")

    print("=" * 55)
    print("RUNNING GNN INFERENCE")
    print("=" * 55)

    # Burn in a few physics steps so initial random velocities settle before inspection.
    for step in range(5):
        env.step()  # advance physics one step

    # Build graph
    data, id_to_idx, drones = build_graph(env)

    print(f"Graph constructed:")
    print(f"  Nodes : {data.x.shape[0]}")
    print(f"  Edges : {data.edge_index.shape[1]}")
    print(f"  Node feature dim : {data.x.shape[1]}")
    print(f"  Edge feature dim : {data.edge_attr.shape[1]}")
    print()

    # Run GNN forward pass
    result = run_inference(model, data, id_to_idx, drones)

    # Print node-level predictions
    print("NODE-LEVEL PREDICTIONS (velocity adjustments):")
    print(f"  {'Drone':<10} {'Role':<12} {'Action (ax, ay)':<25} {'Anomaly Score'}")
    print(f"  {'-'*60}")
    for drone in drones:
        action = result['actions'].get(drone.id, [0,0])
        print(f"  {f'Drone {drone.id}':<10} {drone.role:<12} "
              f"({action[0]:+.4f}, {action[1]:+.4f})       "
              f"{drone.anomaly_score:.4f}"
              f"  {'⚠ ROGUE FLAGGED' if drone.anomaly_score > 0.7 else ''}")

    # Print edge-level predictions
    print(f"\nEDGE-LEVEL PREDICTIONS (top 5 by priority):")
    print(f"  {'Edge':<12} {'Priority Score'}")
    print(f"  {'-'*30}")
    top_edges = sorted(result['edge_priorities'],
                      key=lambda x: x['priority'], reverse=True)[:5]
    for e in top_edges:
        print(f"  {e['source']}→{e['target']:<8} {e['priority']:.4f}")

    # Print graph-level prediction
    print(f"\nGRAPH-LEVEL PREDICTION:")
    print(f"  Swarm Health Score : {result['swarm_health']:.4f}")

    # Print metrics
    metrics = compute_metrics(env)
    print(f"\nENVIRONMENT METRICS:")
    print(f"  Mean cohesion distance : {metrics.get('mean_cohesion_dist', 0):.2f}px")
    print(f"  Rogue detected         : {metrics.get('rogue_detected', False)}")
    print(f"  False positives        : {metrics.get('false_positives', 0)}")
    print(f"  Active children        : {metrics.get('n_children', 0)}")
    print(f"  Active rogues          : {metrics.get('n_rogues', 0)}")

    print("\n" + "=" * 55)
    print("INFERENCE COMPLETE")
    print("=" * 55)

    return result

if __name__ == '__main__':
    import sys
    spawn_rogue = '--no-rogue' not in sys.argv
    run_single_inference(spawn_rogue=spawn_rogue)