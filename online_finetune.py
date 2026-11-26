"""
Online learning / periodic fine-tuning of a pre-trained GNN-DDQN agent for dynamic V2X traffic.

Rather than retraining from scratch whenever the vehicle density changes, this script
  1. loads the pre-trained DDQN and GraphSAGE weights (load_pretrained_agent),
  2. receives a stream of traffic "chunks" (a vehicle count per chunk; a fixed schedule, a bounded
     random walk, or any iterable you supply, e.g. counts measured at a road-side unit),
  3. for every chunk, regenerates the topology and runs a short fine-tuning round:
       - small learning rates for the DDQN and GraphSAGE (default 5e-4 instead of 1e-2),
       - few gradient updates per training step (instead of one per V2V link),
       - low, fixed exploration, so the agent starts from the pre-trained policy,
       - a bounded replay memory that works as a sliding window over the most recent chunks,
         so experience from earlier densities is still replayed (limits forgetting),
  4. evaluates the policy before and after each round on the same (seeded) scenario and rolls
     back the update if V2I rate or V2V reliability degrade beyond a tolerance,
  5. saves accepted weights to --out-dir (the pre-trained files in weight/ are never overwritten)
     and logs one CSV row per round.

Examples
    python online_finetune.py --rounds 6 --densities 20 40 60
    python online_finetune.py --stream random_walk --min-veh 20 --max-veh 80 --rounds 10
    python online_finetune.py --w-energy 0.3 --w-jitter 0.1          # reward weights (lambda)

To test the fine-tuned model with agent.play():
    agent.dqn_weight_path = 'weight/finetune/dqn_weights.h5'
    agent.G.weight_path = 'weight/finetune/GNN_weights.h5'
"""
from __future__ import division, print_function
import argparse
import csv
import itertools
import os
import random
import time

import numpy as np
import tensorflow as tf

from Environment import Environ
from agent import Agent
from replay_memory import ReplayMemory

MIN_VEHICLES = 20   # the environment needs >= n_RB (20) vehicles and samples destinations among the 20% nearest


def build_environment():
    # Same Manhattan grid as main.py
    up_lanes = [3.5 / 2, 3.5 / 2 + 3.5, 250 + 3.5 / 2, 250 + 3.5 + 3.5 / 2, 500 + 3.5 / 2, 500 + 3.5 + 3.5 / 2]
    down_lanes = [250 - 3.5 - 3.5 / 2, 250 - 3.5 / 2, 500 - 3.5 - 3.5 / 2, 500 - 3.5 / 2, 750 - 3.5 - 3.5 / 2,
                  750 - 3.5 / 2]
    left_lanes = [3.5 / 2, 3.5 / 2 + 3.5, 433 + 3.5 / 2, 433 + 3.5 + 3.5 / 2, 866 + 3.5 / 2, 866 + 3.5 + 3.5 / 2]
    right_lanes = [433 - 3.5 - 3.5 / 2, 433 - 3.5 / 2, 866 - 3.5 - 3.5 / 2, 866 - 3.5 / 2, 1299 - 3.5 - 3.5 / 2,
                   1299 - 3.5 / 2]
    return Environ(down_lanes, up_lanes, left_lanes, right_lanes, 750, 1299)


def check_vehicle_count(n_veh):
    # Vehicles are added in groups of 4 (one per direction)
    if n_veh < MIN_VEHICLES or n_veh % 4 != 0:
        raise ValueError('Vehicle count must be a multiple of 4 and >= %d, got %d' % (MIN_VEHICLES, n_veh))
    return n_veh


def start_scenario(agent, n_veh, graph_sage_flag=True):
    # Generate a new topology with n_veh vehicles and rebuild the graph / buffers of the agent
    agent.env.new_random_game(check_vehicle_count(n_veh))
    agent.resize_for_vehicles(n_veh)
    agent.initial_better_state(0, graph_sage_flag)


def load_pretrained_agent(env, dqn_path='weight/dqn_weights.h5', gnn_path='weight/GNN_weights.h5', n_veh=20):
    # Build an Agent and load the pre-trained DDQN and GraphSAGE weights (online and target networks)
    env.new_random_game(check_vehicle_count(n_veh))
    agent = Agent([], env)
    start_scenario(agent, n_veh)
    agent.G.build_networks()                 # subclassed GraphSAGE models must be built before loading
    agent.dqn.model.load_weights(dqn_path)
    agent.dqn.update_target_network()
    agent.G.G_model.load_weights(gnn_path)
    agent.G.update_target_network()
    print('Loaded pre-trained weights: %s, %s' % (dqn_path, gnn_path))
    return agent


# ---------------------------------------------------------------------------
#  Traffic streams: each yields the vehicle count of the next traffic chunk
# ---------------------------------------------------------------------------
def schedule_stream(densities):
    return itertools.cycle([check_vehicle_count(n) for n in densities])


def random_walk_stream(start, low, high, max_step=8, seed=0):
    # Bounded random walk of the vehicle density (multiples of 4)
    rng = random.Random(seed)
    low, high, n = check_vehicle_count(low), check_vehicle_count(high), check_vehicle_count(start)
    while True:
        yield n
        n = int(np.clip(n + 4 * rng.randint(-max_step // 4, max_step // 4), low, high))


class OnlineFineTuner:
    def __init__(self, agent, dqn_lr=5e-4, gnn_lr=5e-4, steps_per_chunk=100, train_every=10,
                 updates_per_train=5, epsilon=0.05, memory_size=60000, batch_size=512, eval_samples=30,
                 rollback=True, rate_tol=0.03, fail_tol=0.02, out_dir='weight/finetune', seed=0):
        self.agent = agent
        self.env = agent.env
        self.steps_per_chunk = steps_per_chunk
        self.eval_samples = eval_samples
        self.rollback = rollback
        self.rate_tol = rate_tol
        self.fail_tol = fail_tol
        self.out_dir = out_dir
        self.log_path = os.path.join(out_dir, 'finetune_log.csv')
        self.rng = random.Random(seed)
        self.global_step = 0
        self.history = []

        # Smaller learning rates (minimum = lr / 10 for the built-in decay)
        agent.dqn.set_learning_rate(dqn_lr, dqn_lr / 10)
        agent.G.set_learning_rate(gnn_lr, gnn_lr / 10)
        # Fewer gradient updates: update every `train_every` steps, at most `updates_per_train` per step
        agent.train_every = agent.G.train_every = train_every
        agent.max_updates_per_step = agent.G.max_updates_per_step = updates_per_train
        # Start from the pre-trained policy instead of the random-exploration schedule
        agent.epsilon_override = epsilon
        # Sliding-window replay over recent traffic chunks
        agent.memory = ReplayMemory(out_dir, memory_size, batch_size)
        # Never overwrite the pre-trained weights; checkpoints are written explicitly by save()
        agent.autosave = agent.G.autosave = False
        agent.dqn_weight_path = os.path.join(out_dir, 'dqn_weights.h5')
        agent.G.weight_path = os.path.join(out_dir, 'GNN_weights.h5')
        os.makedirs(out_dir, exist_ok=True)

    # ---- weights ----
    def _networks(self):
        return [self.agent.dqn.model, self.agent.dqn.target_model, self.agent.G.G_model, self.agent.G.G_model_target]

    def snapshot(self):
        return [[w.copy() for w in net.get_weights()] for net in self._networks()]

    def restore(self, snapshot):
        for net, weights in zip(self._networks(), snapshot):
            net.set_weights(weights)

    def save(self):
        self.agent.dqn.model.save_weights(self.agent.dqn_weight_path)
        self.agent.G.G_model.save_weights(self.agent.G.weight_path)

    # ---- evaluation ----
    def evaluate(self, n_veh, seed):
        # Greedy test on a seeded scenario, so that before/after evaluations of a round are paired.
        # The global RNG state is restored afterwards so training randomness is unaffected.
        np_state, py_state = np.random.get_state(), random.getstate()
        np.random.seed(seed)
        random.seed(seed)
        try:
            self.agent.training = False
            start_scenario(self.agent, n_veh, graph_sage_flag=False)
            rate, fail = self.agent.test_environment(self.eval_samples)
            result = {'v2i_rate': float(rate), 'fail': float(fail)}
            result.update(self.env.get_qos_stats())
        finally:
            self.agent.training = True
            np.random.set_state(np_state)
            random.setstate(py_state)
        return result

    def degraded(self, before, after):
        return (after['v2i_rate'] < before['v2i_rate'] * (1 - self.rate_tol)
                or after['fail'] > before['fail'] + self.fail_tol)

    # ---- one fine-tuning round on a new traffic chunk ----
    def adapt(self, n_veh):
        t0 = time.time()
        snapshot = self.snapshot()
        eval_seed = self.rng.randrange(1 << 30)
        before = self.evaluate(n_veh, eval_seed) if self.rollback else None

        start_scenario(self.agent, n_veh)
        self.agent.GraphSAGE = True
        rewards, terms = [], []
        for _ in range(self.steps_per_chunk):
            self.global_step += 1
            rewards.extend(self.agent.train_one_step(self.global_step))
            terms.extend(self.agent.reward_terms)

        after = self.evaluate(n_veh, eval_seed)
        accepted = not (self.rollback and self.degraded(before, after))
        if accepted:
            self.save()
        else:
            self.restore(snapshot)
            print('[fine-tune] update rejected (performance degraded) -> weights rolled back')

        record = {'round': len(self.history) + 1, 'n_vehicles': n_veh, 'global_step': self.global_step,
                  'accepted': accepted, 'mean_train_reward': float(np.mean(rewards)),
                  'seconds': round(time.time() - t0, 1)}
        for key in ('energy', 'latency', 'jitter'):
            record['mean_%s_penalty' % key] = float(np.mean([t[key] for t in terms]))
        for key, value in after.items():
            record['after_' + key] = value
        if before is not None:
            for key, value in before.items():
                record['before_' + key] = value
        self.history.append(record)
        self._log(record)
        print('[fine-tune] round %d | %d vehicles | V2I rate %s -> %.2f | fail %s -> %.4f | %s' % (
            record['round'], n_veh,
            '%.2f' % before['v2i_rate'] if before else '-', after['v2i_rate'],
            '%.4f' % before['fail'] if before else '-', after['fail'],
            'accepted' if accepted else 'rolled back'))
        return record

    def run(self, stream, rounds):
        for n_veh in itertools.islice(stream, rounds):
            self.adapt(n_veh)
        return self.history

    def _log(self, record):
        new_file = not os.path.exists(self.log_path)
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=sorted(record))
            if new_file:
                writer.writeheader()
            writer.writerow(record)


def parse_args():
    p = argparse.ArgumentParser(description='Periodic fine-tuning of the pre-trained GNN-DDQN on dynamic traffic')
    p.add_argument('--dqn-weights', default='weight/dqn_weights.h5')
    p.add_argument('--gnn-weights', default='weight/GNN_weights.h5')
    p.add_argument('--out-dir', default='weight/finetune')
    p.add_argument('--rounds', type=int, default=6, help='number of traffic chunks / fine-tuning rounds')
    p.add_argument('--stream', choices=['schedule', 'random_walk'], default='schedule')
    p.add_argument('--densities', type=int, nargs='+', default=[20, 40, 60], help='vehicle counts for --stream schedule')
    p.add_argument('--min-veh', type=int, default=20)
    p.add_argument('--max-veh', type=int, default=80)
    p.add_argument('--steps-per-chunk', type=int, default=100)
    p.add_argument('--dqn-lr', type=float, default=5e-4)
    p.add_argument('--gnn-lr', type=float, default=5e-4)
    p.add_argument('--train-every', type=int, default=10)
    p.add_argument('--updates-per-train', type=int, default=5)
    p.add_argument('--epsilon', type=float, default=0.05)
    p.add_argument('--memory-size', type=int, default=60000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--eval-samples', type=int, default=30)
    p.add_argument('--no-rollback', action='store_true')
    p.add_argument('--rate-tol', type=float, default=0.03, help='max relative V2I-rate drop accepted')
    p.add_argument('--fail-tol', type=float, default=0.02, help='max absolute V2V failure-rate rise accepted')
    for name, value in Environ.DEFAULT_REWARD_WEIGHTS.items():
        p.add_argument('--w-' + name, type=float, default=value, help='reward weight lambda_' + name)
    p.add_argument('--seed', type=int, default=123)
    return p.parse_args()


def main():
    args = parse_args()
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    env = build_environment()
    env.set_reward_weights(**{k: getattr(args, 'w_' + k) for k in Environ.DEFAULT_REWARD_WEIGHTS})
    print('Reward weights:', env.reward_weights)

    if args.stream == 'schedule':
        stream = schedule_stream(args.densities)
        first = args.densities[0]
    else:
        first = args.min_veh
        stream = random_walk_stream(first, args.min_veh, args.max_veh, seed=args.seed)

    agent = load_pretrained_agent(env, args.dqn_weights, args.gnn_weights, n_veh=first)
    tuner = OnlineFineTuner(agent, dqn_lr=args.dqn_lr, gnn_lr=args.gnn_lr, steps_per_chunk=args.steps_per_chunk,
                            train_every=args.train_every, updates_per_train=args.updates_per_train,
                            epsilon=args.epsilon, memory_size=args.memory_size, batch_size=args.batch_size,
                            eval_samples=args.eval_samples, rollback=not args.no_rollback,
                            rate_tol=args.rate_tol, fail_tol=args.fail_tol, out_dir=args.out_dir, seed=args.seed)
    tuner.run(stream, args.rounds)
    print('Done. Weights: %s, %s | log: %s' % (agent.dqn_weight_path, agent.G.weight_path, tuner.log_path))


if __name__ == '__main__':
    main()
