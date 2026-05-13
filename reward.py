import numpy as np
from environment import WORLD_SIZE

"""Reward shaping and diagnostic metrics for multi-drone coordination tasks."""

WEIGHTS = {
    'cohesion':    2.0,
    'separation':  1.5,
    'alignment':   1.0,
    'detection':   3.0,
    'connectivity':1.0,
    'boundary':   -2.0,
}

def compute_rewards(env, prev_positions=None):
    """
    Returns dict {drone_id: reward} for all alive non-mothership drones.
    Also returns global swarm reward for QMIX mixing network.
    """
    drones      = [d for d in env.drones if d.alive]
    children    = [d for d in drones if d.role == 'child']
    rogues      = [d for d in drones if d.role == 'rogue']
    mothership  = next((d for d in drones if d.role == 'mothership'), None)

    if not children:
        return {}, 0.0

    positions  = np.array([d.position for d in children])
    velocities = np.array([d.velocity for d in children])

    # ── 1. COHESION: reward for staying close to swarm centroid ──
    centroid      = positions.mean(axis=0)
    distances     = np.linalg.norm(positions - centroid, axis=1)
    r_cohesion    = -distances.mean() / WORLD_SIZE  # normalized [-1, 0]

    # ── 2. SEPARATION: penalty for being too close (collision) ──
    r_sep_per_drone = np.zeros(len(children))
    for i, di in enumerate(children):
        for j, dj in enumerate(children):
            if i == j:
                continue
            dist = np.linalg.norm(di.position - dj.position)
            if dist < 40:
                r_sep_per_drone[i] -= (40 - dist) / 40  # closer = worse

    # ── 3. ALIGNMENT: reward for moving in same direction ──
    if len(velocities) > 1:
        norms = np.linalg.norm(velocities, axis=1, keepdims=True) + 1e-8
        unit  = velocities / norms
        # Remove diagonal self-similarity terms so alignment reflects inter-agent agreement only.
        sim_matrix = unit @ unit.T
        r_alignment = (sim_matrix.sum() - len(children)) / max(len(children)**2 - len(children), 1)
    else:
        r_alignment = 0.0

    # ── 4. ROGUE DETECTION: reward anomaly scores on rogues, ──
    #       penalize false positives on children
    r_detection = 0.0
    if rogues:
        rogue_scores   = np.mean([d.anomaly_score for d in rogues])
        child_scores   = np.mean([d.anomaly_score for d in children])
        r_detection    = rogue_scores - child_scores  # max 1, min -1
    else:
        # No rogue: penalize any high anomaly on children
        child_scores = np.mean([d.anomaly_score for d in children])
        r_detection  = -child_scores

    # ── 5. CONNECTIVITY: reward for maintained comm links ──
    total_possible = len(children) * (len(children) - 1)
    connected      = sum(
        1 for i, di in enumerate(children)
        for j, dj in enumerate(children)
        if i != j and np.linalg.norm(di.position - dj.position) < 200
    )
    r_connectivity = connected / max(total_possible, 1)

    # ── 6. BOUNDARY: penalty for being near edges ──
    margin = 50
    boundary_violations = np.sum(
        (positions < margin) | (positions > WORLD_SIZE - margin)
    ) / (len(children) * 4)
    r_boundary = -boundary_violations

    # ── Per-drone rewards ──
    individual_rewards = {}
    for i, drone in enumerate(children):
        r = (WEIGHTS['cohesion']     * r_cohesion +
             WEIGHTS['separation']   * r_sep_per_drone[i] +
             WEIGHTS['alignment']    * r_alignment +
             WEIGHTS['detection']    * r_detection +
             WEIGHTS['connectivity'] * r_connectivity +
             WEIGHTS['boundary']     * r_boundary)
        individual_rewards[drone.id] = float(r)

    # Global swarm reward intentionally excludes per-agent separation terms to reduce noisy targets.
    # ── Global swarm reward (for QMIX mixing) ──
    global_reward = float(
        WEIGHTS['cohesion']     * r_cohesion     +
        WEIGHTS['alignment']    * r_alignment    +
        WEIGHTS['detection']    * r_detection    +
        WEIGHTS['connectivity'] * r_connectivity +
        WEIGHTS['boundary']     * r_boundary
    )

    return individual_rewards, global_reward


def compute_metrics(env):
    """Human-readable metrics for logging and dashboard."""
    drones    = [d for d in env.drones if d.alive]
    children  = [d for d in drones if d.role == 'child']
    rogues    = [d for d in drones if d.role == 'rogue']

    if not children:
        return {}

    positions = np.array([d.position for d in children])
    centroid  = positions.mean(axis=0)
    distances = np.linalg.norm(positions - centroid, axis=1)

    return {
        'mean_cohesion_dist': float(distances.mean()),
        'max_cohesion_dist':  float(distances.max()),
        'rogue_detected':     any(d.anomaly_score > 0.7 for d in rogues),
        'false_positives':    sum(1 for d in children if d.anomaly_score > 0.7),
        'n_rogues':           len(rogues),
        'n_children':         len(children),
    }