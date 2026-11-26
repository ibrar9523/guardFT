"""
Fair comparison of the original (paper) model and the fine-tuned model, following the paper's
test protocol (Sec. VI-C): several random environments, 200 samples per environment, decisions in
ten batches, greedy actions. Both models are tested on exactly the same seeded scenarios.

Each game is appended to the CSV as soon as it finishes, so partial results survive an interruption.

Examples
    python compare_models.py --model original  --games 10 --out results/paper_protocol_original.csv
    python compare_models.py --model finetuned --games 10 --out results/paper_protocol_finetuned.csv
"""
from __future__ import division, print_function
import argparse
import csv
import os
import random
import time

import numpy as np
import tensorflow as tf

from online_finetune import build_environment, load_pretrained_agent, start_scenario

WEIGHTS = {
    'original': ('weight/dqn_weights.h5', 'weight/GNN_weights.h5'),
    'finetuned': ('weight/finetune/dqn_weights.h5', 'weight/finetune/GNN_weights.h5'),
    'finetuned_v2': ('weight/finetune_v2/dqn_weights.h5', 'weight/finetune_v2/GNN_weights.h5'),
}


def run_game(agent, n_veh, seed, samples):
    # One test environment; seeding makes the scenario identical for every model
    np.random.seed(seed)
    random.seed(seed)
    agent.training = False
    agent.GraphSAGE = False
    start_scenario(agent, n_veh, graph_sage_flag=False)
    rate, fail = agent.test_environment(samples)
    row = {'n_vehicles': n_veh, 'seed': seed, 'v2i_rate': float(rate), 'v2v_success': 1. - float(fail)}
    row.update(agent.env.get_qos_stats())
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='original, finetuned, finetuned_v2, or any name with --weights-dir')
    p.add_argument('--weights-dir', default=None, help='folder with dqn_weights.h5 and GNN_weights.h5 (e.g. weight/ablation_A1)')
    p.add_argument('--densities', type=int, nargs='+', default=[20, 40, 60])
    p.add_argument('--games', type=int, default=10, help='random environments per density')
    p.add_argument('--samples', type=int, default=200, help='test samples per environment (paper: 200)')
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    out = args.out or 'results/paper_protocol_%s.csv' % args.model
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    tf.random.set_seed(args.seed)

    env = build_environment()
    if args.weights_dir:
        weights = (os.path.join(args.weights_dir, 'dqn_weights.h5'), os.path.join(args.weights_dir, 'GNN_weights.h5'))
    elif args.model in WEIGHTS:
        weights = WEIGHTS[args.model]
    else:
        p.error('unknown model %r: pass --weights-dir' % args.model)
    agent = load_pretrained_agent(env, *weights, n_veh=args.densities[0])

    done = set()
    if os.path.exists(out):     # resume: skip games already in the file
        with open(out) as f:
            done = {(int(r['n_vehicles']), int(r['seed'])) for r in csv.DictReader(f)}

    for n_veh in args.densities:
        for g in range(args.games):
            seed = args.seed + 1000 * n_veh + g      # same seeds for every model
            if (n_veh, seed) in done:
                continue
            t0 = time.time()
            row = run_game(agent, n_veh, seed, args.samples)
            row.update({'model': args.model, 'game': g, 'seconds': round(time.time() - t0, 1)})
            new_file = not os.path.exists(out)
            with open(out, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=sorted(row))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            print('[%s] %d veh game %d | V2I %.2f | V2V success %.4f | power %.1f mW | %.0fs' % (
                args.model, n_veh, g, row['v2i_rate'], row['v2v_success'], row['avg_v2v_power_mW'], row['seconds']))


if __name__ == '__main__':
    main()
