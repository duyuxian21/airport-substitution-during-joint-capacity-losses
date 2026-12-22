"""Screen bilateral agreements on one year and solve daily recovery on the other."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import pickle
import time

import numpy as np
import pandas as pd

from audit import CORE, ROOT, OUT, risk
from neighbourhood import load_states, DayLP, upper_bound


def catalogue(net, columns):
    legs = net['legs']
    origin = legs.src.tolist()
    destination = legs.dst.tolist()
    basic, links = [], {}
    for index, (market, path) in enumerate(zip(net['p_od'], net['p_legs'])):
        if len(path) > 1 or path[0] == market:
            basic.append(index)
            continue
        alternative = path[0]
        pairs = [tuple(sorted((codes[market], codes[alternative]))) for codes in (origin, destination)
                 if codes[market] != codes[alternative]]
        if len(pairs) == 1:
            links.setdefault(pairs[0], []).append(index)
    candidates = sorted(pair for pair in links if set(pair).issubset(columns))
    return basic, links, candidates


def priorities(net, columns, values, links, candidates):
    model = DayLP(net)
    available = np.ones((len(values), model.nN))
    available[:, [model.nid[code] for code in columns]] -= values
    nominal = model.c * model.n
    capacity = nominal * np.minimum(available[:, model.src], available[:, model.dst])
    shortage = np.maximum(model.q - capacity, 0.)
    spare = np.maximum(capacity - model.q, 0.)
    result = []
    for pair in candidates:
        indices = links[pair]
        source = model.pod[indices]
        target = np.array([model.p_legs[index][0] for index in indices])
        assert len(target) == len(set(target)) and len(source) == len(set(source))
        fixed = np.minimum(shortage[:, source], model.spare[target]).sum(axis=1)
        joint = np.minimum(shortage[:, source], spare[:, target]).sum(axis=1)
        assert (joint <= fixed + 1e-8).all()
        result.append(dict(Routes=len(indices), Spare=np.minimum(model.q[source], model.spare[target]).sum(),
                           Normal=fixed.mean(), Joint=joint.mean()))
    scores = pd.DataFrame(result)
    return {key: np.argsort(-scores[key].to_numpy(), kind='stable') for key in scores}


def prepare(network, columns):
    global local_net, basic_paths, agreements, monitored, monitored_indices
    with (ROOT/'data/processed'/network).open('rb') as source:
        local_net = pickle.load(source)
    basic_paths, agreements, monitored = catalogue(local_net, columns)
    monitored_indices = [local_net['nodes'].index(code) for code in columns]
    restricted.cache_clear()


@lru_cache(maxsize=2)
def restricted(selection):
    if selection == 'both':
        return DayLP(local_net)
    pairs = agreements if selection == 'single' else [monitored[index] for index in selection]
    keep = sorted(basic_paths + [index for pair in pairs for index in agreements[pair]])
    return DayLP(dict(local_net, p_od=local_net['p_od'][keep], p_legs=[local_net['p_legs'][index] for index in keep]))


def solve_block(job):
    selection, states = job
    solver = restricted(selection)
    answer = []
    for row in states:
        capacity = np.ones(solver.nN)
        capacity[monitored_indices] -= row
        answer.append(solver.solve(capacity)[0])
    return np.asarray(answer)


def evaluate(pool, selection, states):
    batches = [(selection, block) for block in np.array_split(states, min(6, len(states)))]
    return np.concatenate(list(pool.map(solve_block, batches)))


def access_cases(pool, train, year, country, frame, net, orderings, candidates, smoke):
    case = f'{country} {year}'
    with np.load(ROOT/'results/core'/(CORE[case]+'.npz'), allow_pickle=True) as raw:
        assert list(raw['cols']) == list(frame.columns)
        assert np.array_equal(frame.index.values, pd.to_datetime(raw['days']).values)
        full = raw['L']
    values = frame.to_numpy()
    bound = upper_bound(DayLP(net), list(frame.columns), values)
    assert (bound + 1e-8 >= full).all()
    if smoke:
        selected = np.r_[np.argsort(-full)[:3], np.argsort(bound)[:2]]
        full, values, bound = full[selected], values[selected], bound[selected]
        np.testing.assert_allclose(evaluate(pool, 'both', values), full, atol=1e-8)
    floor = np.sort(full)[-int(np.ceil(.05 * len(full)))]
    assert floor > 0
    positions = np.flatnonzero(bound >= floor-1e-8)
    zero = np.zeros(len(full))
    zero[positions] = evaluate(pool, (), values[positions])
    assert (zero[positions] >= full[positions]-1e-8).all()
    positions = positions[zero[positions] >= floor-1e-8]
    assert (np.max(full[np.setdiff1d(np.arange(len(full)), positions)], initial=0) <= floor+1e-8)
    target = risk(zero,.95)
    maximum = target - risk(full,.95)
    if not smoke:
        existing = pd.read_csv(OUT/f'paired_{country}_{year}.csv').iloc[0]
        np.testing.assert_allclose([target, maximum], [existing.without, existing.benefit], atol=1e-8)
    portfolios = {('Single',len(candidates)): 'single', ('Monitored',len(candidates)):tuple(range(len(candidates)))}
    for rule, ordering in orderings.items():
        for budget in ([3] if smoke else [1,3,5,10]):
            portfolios[rule,budget] = tuple(sorted(ordering[:budget]))
    scores = {}
    rows = []
    for (rule,budget), selection in portfolios.items():
        if selection not in scores:
            losses = np.zeros(len(full))
            losses[positions] = evaluate(pool, selection, values[positions])
            assert (losses[positions] <= zero[positions]+1e-8).all()
            assert (losses[positions] >= full[positions]-1e-8).all()
            scores[selection] = losses
        losses = scores[selection]
        if rule != 'Single':
            assert (losses >= scores['single']-1e-8).all()
        if rule in orderings:
            assert (losses >= scores[portfolios['Monitored',len(candidates)]]-1e-8).all()
        benefit = target - risk(losses,.95)
        rows.append(dict(country=country, train=train, test=year, rule=rule,
                         agreements=len(catalogue(net,frame.columns)[1]) if rule=='Single' else budget,
                         without=target, gain=benefit, maximum=maximum, share=benefit/maximum))
    result = pd.DataFrame(rows)
    for label in orderings:
        assert np.all(np.diff(result.loc[result.rule == label,'gain']) >= -1e-8)
    print(case, 'positions',len(positions), 'portfolios',len(scores), flush=True)
    print(result.pivot_table(index='rule',values='share',aggfunc='mean').round(4).to_string(), flush=True)
    return result


def run(country, smoke):
    start = time.monotonic()
    os.environ['REGION'] = 'us' if country == 'US' else 'cn'
    network = 'network_us.pkl' if country == 'US' else 'network.pkl'
    with (ROOT/'data/processed'/network).open('rb') as source:
        net = pickle.load(source)
    states = {year:load_states(year) for year in (2024,2025)}
    columns = list(states[2024].columns)
    assert list(states[2025].columns) == columns
    basic, links, candidates = catalogue(net, columns)
    assert len(basic) > 0 and len(candidates) >= 10
    records = []
    workers = max(1,min(5,(os.cpu_count() or 2)//3))
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare, initargs=(network,columns)) as pool:
        for train, test in [(2024,2025),(2025,2024)]:
            scores = priorities(net,columns,states[train].to_numpy(),links,candidates)
            records.append(access_cases(pool,train,test,country,states[test],net,scores,candidates,smoke))
            print('elapsed',round(time.monotonic()-start,1), flush=True)
    if not smoke:
        pd.concat(records, ignore_index=True).to_csv(OUT/f'agreements_{country}.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('country',choices=['China','US','both'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    for region in (['China','US'] if args.country=='both' else [args.country]):
        run(region,args.smoke)
