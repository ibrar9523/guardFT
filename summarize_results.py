"""
Summarise compare_models.py results next to the paper's reported values.

    python summarize_results.py              # all results/paper_protocol_*.csv files

Only games run on the same seeds by every model are compared (paired comparison).
"""
import csv
import glob
import os
import statistics as st

import numpy as np

PAPER_RATE = dict(zip([20, 40, 60, 80, 100], np.loadtxt('test/DDQN-GNN_rate.txt')))
PAPER_SUCCESS = dict(zip([20, 40, 60, 80, 100], 1 - np.loadtxt('test/DDQN-GNN_p.txt')))


def load():
    data = {}
    for path in sorted(glob.glob('results/paper_protocol_*.csv')):
        for r in csv.DictReader(open(path)):
            data.setdefault(r['model'], {})[(int(r['n_vehicles']), int(r['seed']))] = r
    return data


def main():
    data = load()
    if not data:
        print('No results/paper_protocol_*.csv files found.')
        return
    common = set.intersection(*[set(v) for v in data.values()])
    print('Models: %s | paired games: %d\n' % (', '.join(sorted(data)), len(common)))
    header = '%-14s %4s %5s | %8s %8s | %8s %8s | %8s %9s %9s'
    print(header % ('model', 'veh', 'games', 'V2I', 'paper', 'V2V succ', 'paper', 'power mW', 'delay ms', 'jitter ms'))
    print('-' * 104)
    for n in sorted({k[0] for k in common}):
        keys = sorted(k for k in common if k[0] == n)
        for model in sorted(data):
            rows = [data[model][k] for k in keys]
            m = lambda c: st.mean(float(r[c]) for r in rows)
            print('%-14s %4d %5d | %8.1f %8.1f | %7.1f%% %7.1f%% | %8.1f %9.1f %9.2f' % (
                model, n, len(rows), m('v2i_rate'), PAPER_RATE[n], 100 * m('v2v_success'), 100 * PAPER_SUCCESS[n],
                m('avg_v2v_power_mW'), m('mean_delay_ms'), m('mean_jitter_ms')))
        print()


if __name__ == '__main__':
    main()
