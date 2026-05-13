import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import json
from torch.utils.tensorboard import SummaryWriter

"""QMIX-style MARL trainer that optimizes a multi-head swarm GNN policy."""

from environment import Environment
from graph_builder import build_graph
from gnn_model import SwarmGNN, run_inference
from reward import compute_rewards, compute_metrics
from replay_buffer import ReplayBuffer, EpisodeBuffer

# ── Hyperparameters ──────────────────────────────────────────────────
CONFIG = {
    'episodes':         3000,
    'steps_per_ep':     200,
    'batch_size':       32,
    'gamma':            0.99,
    'lr':               3e-4,
    'eps_start':        1.0,
    'eps_end':          0.05,
    'eps_decay':        0.995,
    'target_update':    20,       # episodes between target net sync
    'min_buffer':       256,      # start training after this many samples
    'save_every':       200,      # save checkpoint every N episodes
    'rogue_every':      3,        # spawn rogue every N episodes
    'dropout_every':    5,        # simulate dropout every N episodes
    'log_dir':          'runs/marl_training',
    'save_dir':         'checkpoints',
}

os.makedirs(CONFIG['save_dir'], exist_ok=True)


class QMIXMixer(nn.Module):
    """
    Monotonic mixing network.
    Takes individual Q-values + global state → joint Q-value.
    Ensures IGM (Individual-Global-Max) principle.
    """
    def __init__(self, n_agents, state_dim=16, mixing_dim=32):
        super().__init__()
        self.n_agents   = n_agents
        self.mixing_dim = mixing_dim

        # Hypernetworks produce weights/biases from global state
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, mixing_dim),
            nn.ReLU(),
            nn.Linear(mixing_dim, n_agents * mixing_dim)
        )
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, mixing_dim),
            nn.ReLU(),
            nn.Linear(mixing_dim, mixing_dim)
        )
        self.hyper_b1 = nn.Linear(state_dim, mixing_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, mixing_dim),
            nn.ReLU(),
            nn.Linear(mixing_dim, 1)
        )

    def forward(self, q_vals, state):
        """
        q_vals: [B, n_agents]
        state:  [B, state_dim]
        """
        B = q_vals.shape[0]

        # Layer 1 — absolute weights for monotonicity
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.mixing_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.mixing_dim)
        h  = torch.relu(torch.bmm(q_vals.unsqueeze(1), w1) + b1)  # [B,1,mix]

        # Layer 2
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.mixing_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        y  = torch.bmm(h, w2) + b2  # [B, 1, 1]

        return y.squeeze(-1).squeeze(-1)  # [B]


def get_global_state(env):
    """Compact global state vector for QMIX mixer."""
    drones = [d for d in env.drones if d.alive]
    feats  = []
    for d in drones[:8]:  # cap at 8 for fixed size
        feats.extend([
            d.position[0] / 600.0,
            d.position[1] / 600.0,
        ])
    # Fixed-size state keeps mixer dimensions static even when swarm size changes.
    # NOTE: By design this caps encoded positions to the first 8 alive agents.
    # Pad to fixed size 16
    while len(feats) < 16:
        feats.append(0.0)
    return torch.tensor(feats[:16], dtype=torch.float).unsqueeze(0)


def epsilon_greedy(actions, epsilon, scale=15.0):
    """Add exploration noise to continuous actions."""
    # Noise is clipped downstream in Environment.step() for stable physics updates.
    if np.random.random() < epsilon:
        noise = np.random.uniform(-scale, scale, np.array(list(actions.values())).shape)
        noisy = {}
        for i, (k, v) in enumerate(actions.items()):
            noisy[k] = [v[0] + noise[i][0], v[1] + noise[i][1]]
        return noisy
    return actions


def actions_to_tensor(actions, drone_ids):
    """Convert action dict to tensor [N, 2]."""
    vals = [actions.get(did, [0.0, 0.0]) for did in drone_ids]
    return torch.tensor(vals, dtype=torch.float)


def rewards_to_tensor(rewards, drone_ids):
    """Convert reward dict to tensor [N]."""
    vals = [rewards.get(did, 0.0) for did in drone_ids]
    return torch.tensor(vals, dtype=torch.float)


class MARLTrainer:
    def __init__(self):
        self.online_gnn  = SwarmGNN()
        self.target_gnn  = SwarmGNN()
        self.target_gnn.load_state_dict(self.online_gnn.state_dict())
        self.target_gnn.eval()

        # Fixed n_agents for mixer (max drones we expect)
        self.mixer        = QMIXMixer(n_agents=8)
        self.target_mixer = QMIXMixer(n_agents=8)
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        self.optimizer = optim.Adam(
            list(self.online_gnn.parameters()) +
            list(self.mixer.parameters()),
            lr=CONFIG['lr']
        )

        self.buffer  = ReplayBuffer(capacity=10000)
        self.writer  = SummaryWriter(CONFIG['log_dir'])
        self.epsilon = CONFIG['eps_start']
        self.episode = 0

        # Training history for dashboard
        self.history = {
            'episode_rewards': [],
            'losses':          [],
            'cohesion':        [],
            'detection_rate':  [],
            'epsilon':         [],
        }

    def _sync_target(self):
        # Periodic hard copy stabilizes bootstrap targets.
        self.target_gnn.load_state_dict(self.online_gnn.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def run_episode(self):
        env = Environment()

        # Curriculum: add rogue periodically
        if self.episode % CONFIG['rogue_every'] == 0:
            env.add_rogue()

        # Curriculum: simulate dropout
        if self.episode % CONFIG['dropout_every'] == 0 and self.episode > 0:
            victim = np.random.choice([d.id for d in env.drones if d.role == 'child'])
            env.toggle_dropout(victim)

        ep_buffer   = EpisodeBuffer()
        ep_reward   = 0.0
        ep_cohesion = []
        detected    = []

        prev_data = None

        for step in range(CONFIG['steps_per_ep']):
            data, id_to_idx, drones = build_graph(env)

            # GNN forward pass
            result = run_inference(self.online_gnn, data, id_to_idx, drones)
            actions = epsilon_greedy(result['actions'], self.epsilon)

            # Step environment
            env.step(actions)

            # Compute rewards
            ind_rewards, global_reward = compute_rewards(env)
            metrics = compute_metrics(env)

            ep_reward   += global_reward
            ep_cohesion.append(metrics.get('mean_cohesion_dist', 300))
            if metrics.get('n_rogues', 0) > 0:
                detected.append(1.0 if metrics.get('rogue_detected') else 0.0)

            # Store transition
            if prev_data is not None:
                self.buffer.push(
                    prev_data, actions, ind_rewards, data,
                    done=(step == CONFIG['steps_per_ep'] - 1)
                )

            ep_buffer.push(data, actions, ind_rewards,
                          done=(step == CONFIG['steps_per_ep'] - 1),
                          metrics=metrics)
            prev_data = data

        return ep_reward, ep_cohesion, detected

    def train_step(self):
        if len(self.buffer) < CONFIG['min_buffer']:
            return None

        graphs, actions, rewards, next_graphs, dones = \
            self.buffer.sample(CONFIG['batch_size'])

        losses = []
        for i in range(len(graphs)):
            g  = graphs[i]
            ng = next_graphs[i]
            r  = rewards[i]

            if g.x.shape[0] == 0:
                continue

            drone_ids = list(range(g.x.shape[0]))

            # Current Q values from online GNN
            node_actions, edge_prio, swarm_health, anomaly, _ = \
                self.online_gnn(g)

            # Q value = swarm health prediction (graph-level)
            q_current = swarm_health.squeeze()

            # Target Q from target GNN
            with torch.no_grad():
                _, _, next_health, _, _ = self.target_gnn(ng)
                q_next = next_health.squeeze()

            # Scalar reward
            r_scalar = float(np.mean(list(r.values()))) if r else 0.0
            done_flag = float(dones[i])

            # Bellman target
            target = r_scalar + CONFIG['gamma'] * q_next * (1 - done_flag)

            loss = nn.MSELoss()(q_current.unsqueeze(0),
                   target.detach().unsqueeze(0))

            # Supervised anomaly loss
            if g.x.shape[0] > 0:
                _, _, _, anomaly, _ = self.online_gnn(g)
                roles = g.x[:, 4:7]  # [ms, child, rogue] one-hot
                rogue_mask = roles[:, 2]  # 1 if rogue
                if rogue_mask.sum() > 0:
                    anomaly_loss = nn.BCELoss()(
                        anomaly.squeeze(),
                        rogue_mask
                    )
                    # Rogue identification is mission-critical, so it gets extra weighting.
                    loss = loss + 2.0 * anomaly_loss
            losses.append(loss)

        if not losses:
            return None

        total_loss = torch.stack(losses).mean()
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.online_gnn.parameters()) +
            list(self.mixer.parameters()), 10.0
        )
        self.optimizer.step()
        return total_loss.item()

    def train(self):
        print("=" * 60)
        print("MARL TRAINING STARTED")
        print(f"Episodes: {CONFIG['episodes']}")
        print(f"Steps/ep: {CONFIG['steps_per_ep']}")
        print(f"Device:   CPU (i7 7600u optimized)")
        print("=" * 60)

        best_reward = -float('inf')

        for ep in range(CONFIG['episodes']):
            self.episode = ep

            # Run episode
            ep_reward, cohesion, detected = self.run_episode()

            # Train
            loss = self.train_step()

            # Decay epsilon
            self.epsilon = max(
                CONFIG['eps_end'],
                self.epsilon * CONFIG['eps_decay']
            )

            # Sync target network
            if ep % CONFIG['target_update'] == 0:
                self._sync_target()

            # Logging
            avg_cohesion = float(np.mean(cohesion)) if cohesion else 300
            det_rate     = float(np.mean(detected)) if detected else 0.0

            self.history['episode_rewards'].append(ep_reward)
            self.history['losses'].append(loss or 0.0)
            self.history['cohesion'].append(avg_cohesion)
            self.history['detection_rate'].append(det_rate)
            self.history['epsilon'].append(self.epsilon)

            self.writer.add_scalar('Reward/episode',    ep_reward,   ep)
            self.writer.add_scalar('Cohesion/mean_dist', avg_cohesion, ep)
            self.writer.add_scalar('Detection/rate',    det_rate,    ep)
            self.writer.add_scalar('Training/epsilon',  self.epsilon, ep)
            if loss:
                self.writer.add_scalar('Loss/qmix', loss, ep)

            # Save best
            if ep_reward > best_reward:
                best_reward = ep_reward
                torch.save({
                    'episode':    ep,
                    'gnn_state':  self.online_gnn.state_dict(),
                    'mixer_state': self.mixer.state_dict(),
                    'optimizer':  self.optimizer.state_dict(),
                    'epsilon':    self.epsilon,
                    'reward':     best_reward,
                }, os.path.join(CONFIG['save_dir'], 'best_model.pt'))

            # Periodic checkpoint
            if ep % CONFIG['save_every'] == 0:
                torch.save({
                    'episode':    ep,
                    'gnn_state':  self.online_gnn.state_dict(),
                    'mixer_state': self.mixer.state_dict(),
                    'epsilon':    self.epsilon,
                    'history':    self.history,
                }, os.path.join(CONFIG['save_dir'], f'checkpoint_{ep}.pt'))

                # Save history for dashboard
                with open('training_history.json', 'w') as f:
                    json.dump(self.history, f)

                loss_str = f"{loss:.4f}" if loss is not None else "0.0000"
                print(f"Ep {ep:4d} | "
                    f"Reward: {ep_reward:7.3f} | "
                    f"Loss: {loss_str} | "
                    f"Cohesion: {avg_cohesion:6.1f} | "
                    f"Detection: {det_rate:.2f} | "
                    f"Eps: {self.epsilon:.3f}")

        # Final save
        torch.save({
            'episode':    CONFIG['episodes'],
            'gnn_state':  self.online_gnn.state_dict(),
            'mixer_state': self.mixer.state_dict(),
            'history':    self.history,
        }, os.path.join(CONFIG['save_dir'], 'final_model.pt'))

        with open('training_history.json', 'w') as f:
            json.dump(self.history, f)

        self.writer.close()
        print("=" * 60)
        print(f"TRAINING COMPLETE — Best reward: {best_reward:.3f}")
        print(f"Model saved to checkpoints/final_model.pt")
        print("=" * 60)


if __name__ == '__main__':
    trainer = MARLTrainer()
    trainer.train()