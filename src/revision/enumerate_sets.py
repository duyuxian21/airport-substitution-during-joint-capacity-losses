"""Compare static and sequential decisions against the previously enumerated optimum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
from itertools import combinations
import os
import sys
import numpy as np
import pandas as pd
from audit import ROOT, OUT
from curves import importance

sys.path.insert(0, str(ROOT/'src/ress'))
model=importlib.import_module('08_benchmark')


def assess(item):
    seed,kind=item
    graph=model.make_instance(seed,kind)
    states,weights,independent=model.joint(graph,seed)
    states=model.LEV[states]
    evaluate=model.loss_fn(graph)
    baseline=evaluate(states)
    original,selected=model.cvar_w(baseline,weights,.95)
    selected /= .05
    nodes=range(model.N)
    partial=np.stack([evaluate(model.harden(states,[node])) for node in nodes])
    restored=np.stack([evaluate(np.where(np.arange(model.N)==node,0.,states)) for node in nodes])
    criteria=importance(selected,partial,restored,weights,baseline)
    saves={}
    for node in nodes:
        saves[(node,)]=original-model.cvar_w(partial[node],weights,.95)[0]
    criteria['Singleton']=np.array(list(saves.values()))
    top={label:np.argsort(-values,kind='stable') for label,values in criteria.items()}
    record=dict(seed=seed,kind=kind)
    chosen=()
    for budget in (1,2,3):
        sets=list(combinations(nodes,budget))
        if budget>1:
            for group in sets:
                future=evaluate(model.harden(states,group))
                saves[group]=original-model.cvar_w(future,weights,.95)[0]
        optimum=max(saves[group] for group in sets)
        chosen=max((group for group in sets if set(chosen).issubset(group)),key=saves.get)
        choices={label:tuple(sorted(order[:budget])) for label,order in top.items()}
        choices['Sequential']=chosen
        for label,group in choices.items():
            record[f'eff_{label}_k{budget}']=saves[group]/optimum if optimum>1e-12 else 1.
            record[f'hit_{label}_k{budget}']=float(abs(saves[group]-optimum)<1e-12)
        record[f'best_{budget}']=optimum
    assert np.isclose(weights.sum(),1.) and np.isclose(independent.sum(),1.)
    assert np.isclose(record['eff_Sequential_k1'],1.)
    return record


def run(smoke):
    jobs=[(seed,kind) for kind in ('parallel','series','mixed') for seed in range(2 if smoke else 400)]
    with ProcessPoolExecutor(max_workers=min(4,max(1,(os.cpu_count() or 2)//3))) as executor:
        frame=pd.DataFrame(list(executor.map(assess,jobs,chunksize=2)))
    values=frame.filter(like='eff_').values
    assert np.isfinite(values).all() and values.min()>=-1e-8 and values.max()<=1.0000001
    print('Instances',len(frame),frame.filter(like='eff_').mean().round(4).to_dict(),flush=True)
    if not smoke:
        OUT.mkdir(parents=True,exist_ok=True)
        frame.to_csv(OUT/'selection.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(True)
    if not args.smoke:
        run(False)
