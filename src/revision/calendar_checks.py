"""Paired removal of endpoint substitution and a separate calendar check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd

from audit import CORE, ROOT, OUT, weights, risk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ress'))
from common import load_states
from lp import DayLP


def initialise(network, columns):
    global models, indices
    with (ROOT/'data/processed'/network).open('rb') as source:
        net = pickle.load(source)
    keep = [index for index,(market,legs) in enumerate(zip(net['p_od'],net['p_legs']))
            if len(legs)>1 or legs[0]==market]
    assert len(keep)<len(net['p_od'])
    restricted = dict(net,p_od=net['p_od'][keep],p_legs=[net['p_legs'][index] for index in keep])
    models = [DayLP(restricted),DayLP(net)]
    indices = np.array([models[0].nid.get(code,-1) for code in columns],int)


def solve(job):
    mode, row = job
    model = models[mode]
    capacity = np.ones(model.nN)
    available = indices>=0
    capacity[indices[available]] -= row[available]
    return model.solve(capacity)[0]


def calculate(executor, mode, values):
    losses = np.zeros(len(values))
    affected = np.flatnonzero(values.max(axis=1)>0)
    order = affected[np.argsort(-values[affected].sum(axis=1))]
    jobs = ((mode,values[index]) for index in order)
    losses[order] = list(executor.map(solve,jobs,chunksize=3))
    return losses


def rotate(values, month, rng):
    shifted = np.empty_like(values)
    for period in np.unique(month):
        indices = np.flatnonzero(month==period)
        block = values[indices]
        delay = rng.integers(0,len(block),size=(1,block.shape[1]))
        positions = (np.arange(len(block))[:,None]-delay)%len(block)
        shifted[indices] = np.take_along_axis(block,positions,axis=0)
        assert np.array_equal(np.sort(shifted[indices],axis=0),np.sort(block,axis=0))
        before = (block>0) & (np.roll(block,1,axis=0)>0)
        after = (shifted[indices]>0) & (np.roll(shifted[indices],1,axis=0)>0)
        assert np.array_equal(before.sum(axis=0),after.sum(axis=0))
    return shifted


def paired(loss_zero,loss_access,level=.95):
    assert (loss_zero+1e-7>=loss_access).all(),(loss_access-loss_zero).max()
    before = risk(loss_zero,level)
    after = risk(loss_access,level)
    gross = weights(loss_zero,level) @ (loss_zero-loss_access)
    displacement = gross-(before-after)
    assert displacement>=-1e-9 and before>=after-1e-7
    return dict(without=before,access=after,gross=gross,displacement=displacement,benefit=before-after)


def analyse(country,smoke=False,replicates=20):
    os.environ['REGION'] = 'us' if country=='US' else 'cn'
    network = 'network_us.pkl' if country=='US' else 'network.pkl'
    workers = max(1,min(6,(os.cpu_count() or 2)//2))
    for year in [2024,2025]:
        case = f'{country} {year}'
        source = ROOT/'results/core'/(CORE[case]+'.npz')
        with np.load(source,allow_pickle=True) as data:
            history = load_states(year).loc[pd.to_datetime(data['days'])]
            assert list(history.columns)==list(data['cols'])
            recorded,reference = data['L'],data['Lsh']
            indices = data['Psh'][:replicates]
        values = history.to_numpy()
        months = history.index.month.to_numpy()
        rng = np.random.default_rng(731000+year)
        start = time.monotonic()
        rows = []
        with ProcessPoolExecutor(max_workers=workers,initializer=initialise,initargs=(network,list(history.columns))) as pool:
            for draw in range(2 if smoke else replicates+1):
                daily = values if not draw else np.take_along_axis(values,indices[draw-1],axis=0)
                access = recorded if not draw else reference[draw-1]
                shifted = rotate(values,months,rng) if draw else None
                if smoke:
                    sample = np.unique(np.r_[np.argsort(-access)[:5],np.arange(0,len(daily),31)])
                    daily,access = daily[sample],access[sample]
                    np.testing.assert_allclose(calculate(pool,1,daily),access,atol=1e-7,rtol=1e-7)
                    if draw:
                        shifted = shifted[sample]
                no_access = calculate(pool,0,daily)
                score = paired(no_access,access)
                score.update(case=case,draw=draw,calendar='recorded' if draw==0 else 'permuted')
                score['rotated'] = risk(calculate(pool,1,shifted),.95) if draw else score['access']
                assert np.isfinite(score['rotated']) and score['rotated']>=0
                rows.append(score)
                if smoke or draw%5==0:
                    print(case,draw,'loss reduction (points)',round(100*score['benefit'],5),'elapsed',round(time.monotonic()-start,1),flush=True)
        frame = pd.DataFrame(rows)
        if smoke:
            assert frame.without.max()>0
        else:
            assert len(frame)==replicates+1
            reference_benefit = frame.benefit.iloc[1:].mean()
            assert reference_benefit>0
            print(case,'fraction',frame.benefit.iloc[0]/reference_benefit,'rotation ratio',recorded.shape,frame.access.iloc[0]/frame.rotated.iloc[1:].mean(),flush=True)
            OUT.mkdir(exist_ok=True,parents=True)
            frame.to_csv(OUT/f'paired_{country}_{year}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('country',choices=['China','US'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    analyse(args.country,smoke=True)
    if not args.smoke:
        analyse(args.country)
