import torch
from torch_geometric.data import Data
import numpy as np
from environment import WORLD_SIZE, COMM_RANGE, DRONE_ROLES

"""Utilities that convert live environment state into PyTorch Geometric graph objects."""

def build_graph(env):
    drones = [d for d in env.drones if d.alive]
    n = len(drones)
    id_to_idx = {d.id: i for i, d in enumerate(drones)}

    # Node features: [x, y, vx, vy, role_ms, role_child, role_rogue, dropout]
    # Position is normalized by world size; velocity is normalized by expected max speed (60).
    node_feats = []
    for d in drones:
        role_vec = [
            1.0 if d.role == 'mothership' else 0.0,
            1.0 if d.role == 'child'      else 0.0,
            1.0 if d.role == 'rogue'      else 0.0,
        ]
        node_feats.append([
            d.position[0] / WORLD_SIZE,
            d.position[1] / WORLD_SIZE,
            d.velocity[0] / 60.0,
            d.velocity[1] / 60.0,
            *role_vec,
            1.0 if d.comm_dropout else 0.0,
        ])

    x = torch.tensor(node_feats, dtype=torch.float)

    # Edges
    edge_index = []
    edge_attr  = []

    for i, di in enumerate(drones):
        if di.comm_dropout:
            continue
        for j, dj in enumerate(drones):
            if i == j or dj.comm_dropout:
                continue
            dist = np.linalg.norm(di.position - dj.position)
            obs  = DRONE_ROLES[di.role]['obs_range']
            if dist < obs:
                rel_pos = (dj.position - di.position) / WORLD_SIZE
                rel_vel = (dj.velocity - di.velocity) / 60.0
                # Mothership links get priority flag
                is_ms_edge = 1.0 if (di.role == 'mothership' or dj.role == 'mothership') else 0.0
                edge_index.append([i, j])
                edge_attr.append([
                    rel_pos[0], rel_pos[1],
                    rel_vel[0], rel_vel[1],
                    dist / WORLD_SIZE,
                    is_ms_edge,
                ])

    if edge_index:
        ei = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        ea = torch.tensor(edge_attr,  dtype=torch.float)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long)
        ea = torch.zeros((0, 6),  dtype=torch.float)

    return Data(x=x, edge_index=ei, edge_attr=ea), id_to_idx, drones


def graph_to_viz(data, id_to_idx, drones):
    """Serialize graph for dashboard — edges with attention weights."""
    idx_to_drone = {v: k for k, v in id_to_idx.items()}
    nodes = []
    for i, d in enumerate(drones):
        nodes.append({
            'id':       d.id,
            'role':     d.role,
            'position': d.position.tolist(),
            'velocity': d.velocity.tolist(),
            'dropout':  d.comm_dropout,
            'anomaly':  float(d.anomaly_score),
            'attention': {str(k): float(v) for k, v in d.attention_weights.items()}
        })

    edges = []
    if data.edge_index.shape[1] > 0:
        ei = data.edge_index.t().tolist()
        ea = data.edge_attr.tolist()
        for (i, j), attr in zip(ei, ea):
            edges.append({
                'source':    idx_to_drone.get(i),
                'target':    idx_to_drone.get(j),
                'dist':      attr[4],
                'is_ms':     attr[5] > 0.5,
                'weight':    attr[4],
            })

    return {'nodes': nodes, 'edges': edges}