"""Two directions of year transfer on the static national networks."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import CORE, OUT, ROOT, risk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ress'))
from common import load_states
from priority import rules
from response import Response
from risk import eval_matrix


def inputs(country, year, smoke):
    path = ROOT / 'results' / 'core' / (CORE[f'{country} {year}']+'.npz')
    with np.load(path, allow_pickle=True) as archive:
        states = load_states(year).loc[pd.to_datetime(archive['days'])]
        assert list(states.columns) == list(archive['cols'])
        base, allocation, isolated, shuffled = [archive[key] for key in ['L','PHI','S','TI0']]
    sample = np.argsort(-base)[:40] if smoke else np.arange(len(states))
    if smoke:
        np.testing.assert_allclose(eval_matrix(states.iloc[sample]), base[sample], atol=1e-7)
    allocation *= (base / np.maximum(allocation.sum(axis=1),1e-12))[:,None]
    return Response(states.iloc[sample], base[sample]), allocation[sample], isolated[sample], shuffled


def run(country, smoke):
    os.environ['REGION'] = 'cn' if country == 'China' else 'us'
    os.environ['NETWORK'] = 'network.pkl' if country == 'China' else 'network_us.pkl'
    os.environ.setdefault('NPROC',str(min(6, max(1,(os.cpu_count() or 2)//2))))
    annual = {year:inputs(country,year,smoke) for year in (2024,2025)}
    assert annual[2024][0].states.columns.equals(annual[2025][0].states.columns)
    records = []
    for train, test in [(2024,2025),(2025,2024)]:
        source, target = annual[train][0], annual[test][0]
        indices = np.arange(source.states.shape[1])
        if smoke:
            indices = np.argsort(-source.states.values.sum(axis=0))[:15]
            restored = source.evaluate([np.arange(source.states.shape[1])], 1.)
            assert np.abs(restored).max() < 1e-7
            unchanged = source.evaluate([[]], .5)
            np.testing.assert_allclose(unchanged[0], source.base, atol=1e-12)
            partial = source.evaluate([np.arange(source.states.shape[1])], .5)
            assert partial.sum() < source.base.sum()
        ranking = rules(*annual[train], indices)
        print(country,train,'training rules complete',flush=True)
        budgets = [1,3] if smoke else [1,3,5,10,15,20]
        keys = [(label,budget) for label in ranking for budget in budgets]
        groups = [ranking[label][:budget] for label,budget in keys]
        for fraction in ([.5] if smoke else [.25,.5,.75]):
            residual = target.evaluate(groups,fraction)
            for level in (.90,.95):
                gains = 1-risk(residual,level)/risk(target.base,level)
                for (rule,budget),gain in zip(keys,gains):
                    records.append(dict(country=country,train=train,test=test,rule=rule,budget=budget,
                                        fraction=fraction,level=level,reduction=gain))
    results = pd.DataFrame(records)
    assert results.reduction.between(-1e-6,1.000001).all()
    assert np.isfinite(results.reduction).all()
    print(results.query('fraction==.5 and level==.90').groupby(['rule','train']).reduction.mean().unstack().round(4))
    if not smoke:
        OUT.mkdir(exist_ok=True,parents=True)
        results.to_csv(OUT / ('transfer_'+country+'.csv'), index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('country',choices=['China','US'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--checked-run',action='store_true')
    args = parser.parse_args()
    if args.checked_run:
        run(args.country,True)
        run(args.country,False)
    else:
        run(args.country,args.smoke)
