import numpy as np
import random
from collections import deque
import torch
from torch_geometric.data import Data, Batch

"""Experience storage helpers for off-policy replay and per-episode bookkeeping."""

class ReplayBuffer:
    """
    Stores (graph, actions, rewards, next_graph, done) tuples.
    Samples random minibatches for QMIX training.
    """
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, graph, actions, rewards, next_graph, done):
        """
        graph       : torch_geometric Data object
        actions     : dict {drone_id: [ax, ay]}
        rewards     : dict {drone_id: float}
        next_graph  : torch_geometric Data object
        done        : bool
        """
        self.buffer.append((graph, actions, rewards, next_graph, done))

    def sample(self, batch_size):
        # Uniform random sampling keeps implementation simple and unbiased over stored transitions.
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))

        graphs      = []
        next_graphs = []
        actions     = []
        rewards     = []
        dones       = []

        for g, a, r, ng, d in batch:
            graphs.append(g)
            next_graphs.append(ng)
            actions.append(a)
            rewards.append(r)
            dones.append(d)

        return graphs, actions, rewards, next_graphs, dones

    def __len__(self):
        return len(self.buffer)


class EpisodeBuffer:
    """
    Stores full episodes for on-policy methods.
    Clears after each training update.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        self.graphs   = []
        self.actions  = []
        self.rewards  = []
        self.dones    = []
        self.metrics  = []

    def push(self, graph, actions, rewards, done, metrics=None):
        self.graphs.append(graph)
        self.actions.append(actions)
        self.rewards.append(rewards)
        self.dones.append(done)
        self.metrics.append(metrics or {})

    def compute_returns(self, gamma=0.99):
        """Compute discounted returns for each step."""
        returns = []
        R = 0.0
        for r, done in zip(reversed(self.rewards), reversed(self.dones)):
            if done:
                R = 0.0
            # r is dict {drone_id: reward} — take mean as scalar
            r_scalar = float(np.mean(list(r.values()))) if r else 0.0
            R = r_scalar + gamma * R
            returns.insert(0, R)
        return returns

    def __len__(self):
        return len(self.graphs)