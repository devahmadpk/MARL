import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, MessagePassing
from torch_geometric.utils import softmax

"""GNN model definitions used for swarm control, link prioritization, and anomaly scoring."""

NODE_IN   = 8
EDGE_IN   = 6
HIDDEN    = 64
NODE_OUT  = 2   # velocity adjustment (ax, ay)
EDGE_OUT  = 1   # edge priority score
GRAPH_OUT = 1   # swarm health score

# NOTE: These dimensions must stay aligned with features emitted by graph_builder.build_graph.


class AttentionEdgeConv(MessagePassing):
    """SAGEConv with edge features + attention weights stored for visualization."""
    def __init__(self, in_ch, edge_ch, out_ch):
        super().__init__(aggr='add')
        self.lin_msg  = nn.Linear(in_ch + edge_ch, out_ch)
        self.lin_self = nn.Linear(in_ch, out_ch)
        self.att      = nn.Linear(out_ch, 1)
        self.last_attn = None   # saved for dashboard

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr, index):
        msg  = F.relu(self.lin_msg(torch.cat([x_j, edge_attr], dim=-1)))
        attn = self.att(msg)
        attn = softmax(attn, index)
        self.last_attn = attn.detach()
        return attn * msg

    def update(self, aggr_out, x):
        return F.relu(aggr_out + self.lin_self(x))


class SwarmGNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Two message-passing layers
        self.conv1 = AttentionEdgeConv(NODE_IN,  EDGE_IN,  HIDDEN)
        self.conv2 = AttentionEdgeConv(HIDDEN,   EDGE_IN,  HIDDEN)

        # Node-level head: predict velocity adjustment
        self.node_head = nn.Sequential(
            nn.Linear(HIDDEN, 32),
            nn.ReLU(),
            nn.Linear(32, NODE_OUT),
            nn.Tanh()           # output in [-1, 1]
        )

        # Edge-level head: predict communication priority
        self.edge_head = nn.Sequential(
            nn.Linear(HIDDEN * 2 + EDGE_IN, 32),
            nn.ReLU(),
            nn.Linear(32, EDGE_OUT),
            nn.Sigmoid()
        )

        # Graph-level head: predict swarm health
        self.graph_head = nn.Sequential(
            nn.Linear(HIDDEN, 32),
            nn.ReLU(),
            nn.Linear(32, GRAPH_OUT),
            nn.Sigmoid()
        )

        # Anomaly scorer (detects rogue nodes)
        self.anomaly_head = nn.Sequential(
            nn.Linear(HIDDEN, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, data):
        x, ei, ea = data.x, data.edge_index, data.edge_attr

        if ei.shape[1] == 0:
            # Graph can be temporarily disconnected (e.g., heavy dropout); return neutral outputs.
            n = x.shape[0]
            zeros = torch.zeros(n, NODE_OUT)
            return zeros, torch.zeros(0, EDGE_OUT), torch.tensor([[0.5]]), torch.zeros(n, 1), None

        # Layer 1
        h = self.conv1(x, ei, ea)
        # Layer 2
        h = self.conv2(h, ei, ea)
        attn = self.conv2.last_attn   # [E, 1]

        # Node predictions
        node_actions = self.node_head(h)            # [N, 2]
        anomaly      = self.anomaly_head(h)         # [N, 1]

        # Edge predictions
        src, dst = ei[0], ei[1]
        edge_feats = torch.cat([h[src], h[dst], ea], dim=-1)
        edge_prio  = self.edge_head(edge_feats)     # [E, 1]

        # Graph prediction (mean pooling)
        graph_feat   = h.mean(dim=0, keepdim=True)
        swarm_health = self.graph_head(graph_feat)  # [1, 1]

        return node_actions, edge_prio, swarm_health, anomaly, attn


def run_inference(model, data, id_to_idx, drones):
    """Run forward pass, return results as plain dicts for server."""
    model.eval()
    with torch.no_grad():
        node_actions, edge_prio, swarm_health, anomaly, attn = model(data)

    idx_to_id = {v: k for k, v in id_to_idx.items()}

    # Side effect by design: attach latest anomaly score to each Drone for dashboard/logging paths.
    for i, d in enumerate(drones):
        d.anomaly_score = float(anomaly[i])

    # Side effect by design: cache attention weights for edge visualization on the tactical map.
    if attn is not None and data.edge_index.shape[1] > 0:
        src_list = data.edge_index[0].tolist()
        dst_list = data.edge_index[1].tolist()
        attn_list = attn.squeeze().tolist()
        if isinstance(attn_list, float):
            attn_list = [attn_list]
        for s, d_idx, w in zip(src_list, dst_list, attn_list):
            drone_id = idx_to_id.get(s)
            target_id = idx_to_id.get(d_idx)
            if drone_id is not None:
                for d in drones:
                    if d.id == drone_id:
                        d.attention_weights[target_id] = w

    # Build action map {drone_id: [ax, ay]}
    actions = {}
    for i, drone in enumerate(drones):
        actions[drone.id] = node_actions[i].tolist()

    # Edge priorities
    edge_priorities = []
    if data.edge_index.shape[1] > 0:
        for k, (s, t) in enumerate(data.edge_index.t().tolist()):
            edge_priorities.append({
                'source': idx_to_id.get(s),
                'target': idx_to_id.get(t),
                'priority': float(edge_prio[k])
            })

    return {
        'actions':       actions,
        'swarm_health':  float(swarm_health[0][0]),
        'edge_priorities': edge_priorities,
    }