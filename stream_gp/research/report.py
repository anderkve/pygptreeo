"""Tables of the runs that bench.py has stored.

    python report.py SUITE [--seed 11] [--stream uniform] [--targets] [--by_target] [--chosen]

Errors and CRPS are relative to the first method (geometric mean over the runs).
Only runs that all listed methods have are used.
"""
import argparse
import os

import numpy as np
from scipy.stats import norm

import bench

METHODS = ['tree', 'neighbours', 'oblique', 'hybrid', 'oblique_neighbours', 'hybrid_neighbours', 'hybrid_at_once', 'stream', 'stream_no_network']


def rms(e):
    return np.sqrt(np.mean(e ** 2))


def crps(e, s):
    s = np.maximum(s, 1e-12 * np.ptp(e))
    z = e / s
    return np.mean(s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))


def measures(run, method):
    f = np.load(bench.path_of(run, method))
    y, sd, e, N = f['y'], f['sd'], f['mu'] - f['y'], len(f['y'])
    late, t = slice(3 * N // 4, None), f['test_mu'] - f['y_test']
    blocks = [np.mean(np.abs(e[a:a + N // 10]) <= sd[a:a + N // 10]) for a in range(N // 10, N, N // 10)]
    return dict(late=rms(e[late]) / np.ptp(y), first=rms(e[20:100]) / np.ptp(y), early=rms(e[100:1000]) / np.ptp(y), test=rms(t) / np.ptp(f['y_test']),
                pilot=rms(e[500:1000]), small=np.mean(sd[N // 4:] < 0.01 * np.ptp(y)),
                crps=crps(e[late], sd[late]) / np.ptp(y), cover=np.mean(np.abs(e[late]) <= sd[late]),
                cover2=np.mean(np.abs(e[late]) <= 2 * sd[late]),
                low=min(blocks), high=max(blocks), far=np.mean(np.abs(e[late]) > 5 * sd[late]),
                test_cover=np.mean(np.abs(t) <= f['test_sd']), update=1e3 * f['tu'].mean(), predict=1e3 * f['tp'].mean(),
                window=np.array([rms(e[a:a + N // 20]) for a in range(0, N, N // 20)]) / np.ptp(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suite'); ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--seed', type=int); ap.add_argument('--stream'); ap.add_argument('--target', default='')
    ap.add_argument('--targets', action='store_true', help='also the late error of every run')
    ap.add_argument('--by_target', action='store_true', help='also the late error per target, relative to the first method')
    ap.add_argument('--chosen', action='store_true',
                    help='also each method where its error over points 500 to 1000 is below that of the first method, and the first method elsewhere')
    a = ap.parse_args()
    methods = a.methods.split(',')
    runs = [r for s in a.suite.split(',') for r in bench.suite(s) if (a.seed or r[4]) == r[4] and (a.stream or r[1]) == r[1]
            and r[0].endswith(a.target)]
    methods = [m for m in methods if any(os.path.exists(bench.path_of(r, m)) for r in runs)]
    complete = [r for r in runs if all(os.path.exists(bench.path_of(r, m)) for m in methods)]
    M = {m: [measures(r, m) for r in complete] for m in methods}
    if a.targets:
        print('late error, % of range'.ljust(38), *[m[:18].rjust(18) for m in methods], sep='')
        for i, r in enumerate(complete):
            print(f'{r[0]} {r[1]} {r[4]}'.ljust(38), *[f"{100 * M[m][i]['late']:18.3f}" for m in methods], sep='')
        print()
    base = M[methods[0]]
    if a.by_target:
        print(f'| target | {methods[0]}, % of range | ' + ' | '.join(methods[1:]) + ' | sigma above 1% of the range: '
              + ' / '.join(methods) + ' |\n|---' + '|---:' * (len(methods) + 1) + '|')
        for target in dict.fromkeys(r[0] for r in complete):
            rows = [i for i, r in enumerate(complete) if r[0] == target]
            mean = lambda m: np.exp(np.mean([np.log(M[m][i]['late'] / base[i]['late']) for i in rows]))
            print(f"| {target} | {100 * np.exp(np.mean([np.log(base[i]['late']) for i in rows])):.2g} | "
                  + ' | '.join(f'{mean(m):.2f}' for m in methods[1:]) + ' | '
                  + ' / '.join(f"{1 - np.mean([M[m][i]['small'] for i in rows]):.1%}" for m in methods) + ' |')
        print()
    if a.chosen:
        print('| | late error | wins | losses by more than 10% | worst run | sigma below 1% of the range |\n|---|---:|---:|---:|---:|---:|')
        for m in methods:
            for chosen in ((False, True) if m != methods[0] else (False,)):
                pick = [x if not chosen or x['pilot'] < b['pilot'] else b for x, b in zip(M[m], base)]
                ratio = np.array([x['late'] / b['late'] for x, b in zip(pick, base)])
                print(f"| {m}{', if better on points 500 to 1000' if chosen else ''} | {np.exp(np.mean(np.log(ratio))):.2f} | {np.mean(ratio < 1):.0%} "
                      f"| {np.mean(ratio > 1.1):.0%} | {ratio.max():.2f} | {np.mean([x['small'] for x in pick]):.1%} |")
        print()
    print(f'{len(complete)} of {len(runs)} runs')
    print('| | late error | wins | error 20-100 | error 100-1000 | error on uniform test points | CRPS | coverage | lowest / highest block '
          '| beyond 5 sigma, % | coverage, test points | points to reach the final error | update, ms | predict, ms |')
    print('|---' * 14 + '|')
    for m in methods:
        q = lambda k: np.array([x[k] for x in M[m]])
        ratio = lambda k: np.exp(np.mean([np.log(x[k] / b[k]) for x, b in zip(M[m], base)]))
        needed = []
        for x, b in zip(M[m], base):
            enough = np.flatnonzero(x['window'] <= b['late'])
            needed.append((enough[0] + 1) / 20 if len(enough) else 1.0)
        print(f"| {m} | {ratio('late'):.2f} | {np.mean([x['late'] < b['late'] for x, b in zip(M[m], base)]):.0%} | {ratio('first'):.2f} | {ratio('early'):.2f} "
              f"| {ratio('test'):.2f} | {ratio('crps'):.2f} | {q('cover').mean():.2f} | {q('low').mean():.2f} / {q('high').mean():.2f} | {100 * q('far').mean():.1f} "
              f"| {q('test_cover').mean():.2f} | {np.median(needed):.0%} | {q('update').mean():.2f} | {q('predict').mean():.2f} |")


if __name__ == '__main__':
    main()
