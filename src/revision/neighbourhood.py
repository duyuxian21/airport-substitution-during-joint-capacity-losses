"""Paired tail losses with independent or locally synchronised airport calendars."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from audit import CORE, ROOT, OUT, risk
from calendar_checks import initialise, load_states, solve
from lp import DayLP


def neighbourhoods(net, columns):
    positions = {airport: index for index, airport in enumerate(columns)}
    edges = [(positions[airport], positions[other]) for airport in columns
             for other in net['subs'][airport] if other in positions]
    graph = coo_matrix((np.ones(len(edges)), np.array(edges).T), shape=(len(columns), len(columns)))
    count, labels = connected_components(graph, directed=False)
    leaders = np.array([np.flatnonzero(labels == group)[0] for group in range(count)])
    representative = leaders[labels]
    assert all(representative[left] == representative[right] for left, right in edges)
    return representative, int((np.bincount(labels) > 1).sum()), int((np.bincount(labels) > 1)[labels].sum())


def synchronise(values, dates, permutation, leaders):
    positions = permutation[:, leaders]
    assert np.all(dates.month.to_numpy()[positions] == dates.month.to_numpy()[:, None])
    assert np.all(np.sort(positions, axis=0) == np.arange(len(values))[:, None])
    result = np.take_along_axis(values, positions, axis=0)
    for leader in np.unique(leaders):
        members = leaders == leader
        if members.sum() > 1:
            assert np.array_equal(result[:, members], values[positions[:, leader]][:, members])
    return result


def upper_bound(model, columns, values):
    remaining = np.ones((len(values), model.nN))
    remaining[:, [model.nid[airport] for airport in columns]] -= values
    load = np.minimum(remaining[:, model.src], remaining[:, model.dst])
    spare = np.maximum(model.q - load * (model.c * model.n), 0)
    return spare.sum(axis=1) / model.Q + 1e-9


def batch_solve(pool, states, mode, positions):
    return list(pool.map(solve, ((mode, states[index]) for index in positions), chunksize=1))


def solve_tail(pool, model, columns, states, access=None, smoke=False):
    upper = upper_bound(model, columns, states)
    order = np.argsort(-upper)
    retained = int(np.ceil(.05 * len(order))) + 7
    result = np.zeros((2, len(order)))
    if access is not None:
        result[1] = access
        assert (result[1] <= upper + 1e-8).all()
    access_bound = upper.copy()
    for start in range(0, len(order), 12):
        if start >= retained and upper[order[start]] < np.partition(result[0], -retained)[-retained] - 1e-8:
            break
        positions = order[start:start+12]
        result[0, positions] = batch_solve(pool, states, 0, positions)
        assert (result[0, positions] <= upper[positions] + 1e-8).all()
        access_bound[positions] = result[0, positions] + 1e-9
    if access is None:
        order = np.argsort(-access_bound)
        for start in range(0, len(order), 12):
            if start >= retained and access_bound[order[start]] < np.partition(result[1], -retained)[-retained] - 1e-8:
                break
            positions = order[start:start+12]
            result[1, positions] = batch_solve(pool, states, 1, positions)
    assert (result[1] <= access_bound + 1e-8).all()
    for series in result:
        floor = np.partition(series, -retained)[-retained]
        series[series < floor] = 0.
    if smoke:
        for mode in (0, 1):
            complete = np.asarray(batch_solve(pool, states, mode, range(len(order))))
            assert (complete <= upper + 1e-8).all()
            if mode == 1 and access is not None:
                np.testing.assert_allclose(access, complete, atol=1e-8)
            np.testing.assert_allclose(np.sort(complete)[-retained:], np.sort(result[mode])[-retained:], atol=1e-8)
    return result


def reductions(losses):
    zero, access = losses
    cutoff = np.partition(zero, -int(np.ceil(.05 * len(zero))))[-int(np.ceil(.05 * len(zero)))]
    assert (access[zero == 0] <= cutoff + 1e-8).all()
    return risk(zero, .95) - risk(access, .95)


def deletion_check(arms):
    days = arms[0][0].shape[1]
    starts = np.arange(days-6)
    indices = np.arange(days-7)[None, :]
    retained = indices + 7 * (indices >= starts[:, None])
    def series(pair):
        return risk(pair[0, retained], .95) - risk(pair[1, retained], .95)
    observed = series(arms[0][0])
    reference = np.mean([series(pair) for pair in arms[1]], axis=0)
    assert np.minimum(observed, reference).min() > -1e-8
    gap = reference - observed
    valid = reference > 1e-8
    ratio = observed[valid] / reference[valid]
    return dict(windows=len(starts), below=int((gap > 1e-8).sum()), valid=int(valid.sum()),
                smallest_gap=gap.min(), largest_gap=gap.max(), low=ratio.min(), high=ratio.max())


def run(country, smoke, workers):
    os.environ['REGION'] = 'us' if country == 'US' else 'cn'
    network = 'network_us.pkl' if country == 'US' else 'network.pkl'
    with (ROOT / 'data/processed' / network).open('rb') as source:
        net = pickle.load(source)
    model = DayLP(net)
    output = []
    checks = []
    start = time.monotonic()
    for year in [2024, 2025]:
        case = f'{country} {year}'
        with np.load(ROOT / 'results/core' / (CORE[case]+'.npz'), allow_pickle=True) as raw:
            states = load_states(year).loc[pd.to_datetime(raw['days'])]
            assert list(states.columns) == list(raw['cols'])
            access = np.vstack([raw['L'], raw['Lsh'][:20]])
            permutations = raw['Psh'][:20]
        columns = list(states.columns)
        leaders, groups, members = neighbourhoods(net, columns)
        values = states.to_numpy()
        existing = pd.read_csv(OUT / f'paired_{country}_{year}.csv')
        arms = [[], [], []]
        with ProcessPoolExecutor(max_workers=workers, initializer=initialise, initargs=(network, columns)) as pool:
            for draw in range(2 if smoke else 21):
                for arm in ([0] if draw == 0 else [1, 2]):
                    if arm == 0:
                        matrix = values
                    elif arm == 1:
                        matrix = np.take_along_axis(values, permutations[draw-1], axis=0)
                    else:
                        matrix = synchronise(values, states.index, permutations[draw-1], leaders)
                    saved = access[draw] if arm != 2 else None
                    if smoke:
                        order = np.argsort(-upper_bound(model, columns, matrix))
                        sample = np.sort(np.r_[order[:5], order[5:365:12]])
                        matrix = matrix[sample]
                        saved = saved[sample] if saved is not None else None
                    pair = solve_tail(pool, model, columns, matrix, saved, smoke)
                    gain = reductions(pair)
                    assert gain >= -1e-8
                    if not smoke and arm != 2:
                        np.testing.assert_allclose(gain, existing.loc[draw, 'benefit'], atol=1e-8)
                    arms[arm].append(pair)
                    output.append(dict(case=case, groups=groups, members=members, draw=draw,
                                       calendar=['recorded','independent','local'][arm],
                                       without=risk(pair[0], .95), access=risk(pair[1], .95), benefit=gain))
                if smoke or draw % 5 == 0:
                    print(case, draw, 'groups', groups, 'members', members, 'elapsed', round(time.monotonic()-start,1), flush=True)
        check = deletion_check(arms)
        if not smoke:
            assert check['valid'] == check['windows']
        checks.append(dict(case=case, **check))
        print(case, check, flush=True)
    if not smoke:
        frame = pd.DataFrame(output)
        print(frame.groupby(['case','calendar']).benefit.agg(['mean','std']).round(7), flush=True)
        frame.to_csv(OUT / f'neighbours_{country}.csv', index=False)
        pd.DataFrame(checks).to_csv(OUT / f'weeks_{country}.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('country', choices=['US','China','both'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    workers = max(1, min(6, (os.cpu_count() or 2)//2))
    for region in (['China', 'US'] if args.country == 'both' else [args.country]):
        run(region, args.smoke, workers)
