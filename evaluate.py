import torch
import numpy as np
import json
import os
from environment import Environment
from graph_builder import build_graph
from gnn_model import SwarmGNN, run_inference
from reward import compute_rewards, compute_metrics

"""Batch evaluator for baseline, untrained GNN, and trained GNN across fixed scenarios."""

EVAL_EPISODES = 50
STEPS_PER_EP  = 200

def run_eval_episode(model, use_gnn=True, spawn_rogue=True, spawn_dropout=False):
    env = Environment()
    if spawn_rogue:
        env.add_rogue()
    if spawn_dropout:
        victim = np.random.choice([d.id for d in env.drones if d.role == 'child'])
        env.toggle_dropout(victim)

    ep_metrics = {
        'cohesion':       [],
        'detection':      [],
        'false_positives':[],
        'connectivity':   [],
        'rewards':        [],
    }

    for step in range(STEPS_PER_EP):
        data, id_to_idx, drones = build_graph(env)

        if use_gnn and model is not None:
            result  = run_inference(model, data, id_to_idx, drones)
            actions = result['actions']
        else:
            # Baseline: pure physics, no GNN
            actions = {}

        env.step(actions)
        _, global_reward = compute_rewards(env)
        metrics = compute_metrics(env)

        ep_metrics['cohesion'].append(metrics.get('mean_cohesion_dist', 300))
        ep_metrics['detection'].append(1.0 if metrics.get('rogue_detected') else 0.0)
        ep_metrics['false_positives'].append(metrics.get('false_positives', 0))
        # Connectivity is measured as fraction of alive drones that still have at least one nearby peer.
        ep_metrics['connectivity'].append(
            sum(1 for d in env.drones
                if d.alive and not d.comm_dropout
                and any(np.linalg.norm(d.position - o.position) < 200
                        for o in env.drones if o.id != d.id and o.alive))
            / max(len([d for d in env.drones if d.alive]), 1)
        )
        ep_metrics['rewards'].append(global_reward)

    return {k: float(np.mean(v)) for k, v in ep_metrics.items()}


def evaluate(model_path=None):
    print("=" * 60)
    print("MARL EVALUATION")
    print("=" * 60)

    # Load trained model
    trained_model = SwarmGNN()
    loaded = False
    if model_path and os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location='cpu')
        trained_model.load_state_dict(ckpt['gnn_state'])
        trained_model.eval()
        loaded = True
        print(f"Loaded: {model_path}")
    else:
        # Try default paths
        for path in ['checkpoints/best_model.pt', 'checkpoints/final_model.pt']:
            if os.path.exists(path):
                ckpt = torch.load(path, map_location='cpu')
                trained_model.load_state_dict(ckpt['gnn_state'])
                trained_model.eval()
                loaded = True
                print(f"Loaded: {path}")
                break

    if not loaded:
        print("No trained model found. Evaluating untrained GNN vs baseline.")

    untrained_model = SwarmGNN()  # random weights
    untrained_model.eval()

    results = {
        'baseline':  {'normal': [], 'rogue': [], 'dropout': []},
        'untrained': {'normal': [], 'rogue': [], 'dropout': []},
        'trained':   {'normal': [], 'rogue': [], 'dropout': []},
    }

    # Scenario matrix used by dashboard comparison page.
    scenarios = [
        ('normal',  True,  False),
        ('rogue',   True,  False),
        ('dropout', True,  True),
    ]

    for scenario, spawn_rogue, spawn_dropout in scenarios:
        print(f"\nScenario: {scenario.upper()} "
              f"({'+ rogue' if spawn_rogue else ''}"
              f"{' + dropout' if spawn_dropout else ''})")

        for ep in range(EVAL_EPISODES):
            # Baseline: pure physics
            r = run_eval_episode(None, use_gnn=False,
                                spawn_rogue=spawn_rogue,
                                spawn_dropout=spawn_dropout)
            results['baseline'][scenario].append(r)

            # Untrained GNN
            r = run_eval_episode(untrained_model, use_gnn=True,
                                spawn_rogue=spawn_rogue,
                                spawn_dropout=spawn_dropout)
            results['untrained'][scenario].append(r)

            # Trained GNN
            r = run_eval_episode(trained_model, use_gnn=True,
                                spawn_rogue=spawn_rogue,
                                spawn_dropout=spawn_dropout)
            results['trained'][scenario].append(r)

            if (ep + 1) % 10 == 0:
                print(f"  Episode {ep+1}/{EVAL_EPISODES}")

    # Aggregate
    summary = {}
    for model_name in ['baseline', 'untrained', 'trained']:
        summary[model_name] = {}
        for scenario in ['normal', 'rogue', 'dropout']:
            eps = results[model_name][scenario]
            summary[model_name][scenario] = {
                k: round(float(np.mean([e[k] for e in eps])), 3)
                for k in eps[0].keys()
            }

    # Print comparison table
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    metrics_to_show = ['cohesion', 'detection', 'rewards', 'connectivity']

    for scenario in ['normal', 'rogue', 'dropout']:
        print(f"\nScenario: {scenario.upper()}")
        print(f"{'Metric':<20} {'Baseline':>12} {'Untrained':>12} {'Trained':>12}")
        print("-" * 58)
        for m in metrics_to_show:
            b = summary['baseline'][scenario][m]
            u = summary['untrained'][scenario][m]
            t = summary['trained'][scenario][m]
            print(f"{m:<20} {b:>12.3f} {u:>12.3f} {t:>12.3f}")

    # Save for dashboard
    with open('eval_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to eval_results.json")
    print("=" * 60)

    return summary


if __name__ == '__main__':
    evaluate()