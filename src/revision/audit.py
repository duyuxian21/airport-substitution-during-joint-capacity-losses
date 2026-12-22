"""Daily risk accounting for four network-years. All losses are demand shares."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'revision'
CORE = {'China 2024': 'core_2024', 'China 2025': 'core_full',
        'US 2024': 'core_us_full_2024', 'US 2025': 'core_us_full_2025'}


def weights(values, level):
    mass = (1 - level) * values.shape[-1]
    cutoff = np.sort(values, axis=-1)[..., -int(np.ceil(mass)), None]
    above = values > cutoff
    tied = values == cutoff
    share = (mass - above.sum(axis=-1, keepdims=True)) / tied.sum(axis=-1, keepdims=True)
    return (above + tied * share) / mass


def risk(values, level):
    return (weights(values, level) * values).sum(axis=-1)


def components(loss, isolated, level):
    anchor = weights(isolated, level)
    full = risk(loss, level)
    baseline = (anchor * isolated).sum(axis=-1)
    fixed = (anchor * (loss - isolated)).sum(axis=-1)
    change = full - baseline - fixed
    assert change.min() >= -1e-10
    return dict(tail=full, single=baseline, fixed=fixed, reorder=change,
                overlap=np.minimum(weights(loss, level), anchor).sum(axis=-1),
                frequency=(loss > 1e-9).mean(axis=-1), mean=loss.mean(axis=-1))


def audit(case, smoke):
    with np.load(ROOT / 'results' / 'core' / (CORE[case] + '.npz'), allow_pickle=True) as archive:
        count = 3 if smoke else len(archive['Lsh'])
        loss = np.vstack([archive['L'], archive['Lsh'][:count]])
        isolated = np.vstack([archive['S'].sum(axis=1), archive['Ash'][:count]])
    assert np.allclose(isolated.sum(axis=1), isolated[0].sum(), atol=1e-9, rtol=0)
    assert np.isfinite(loss).all() and np.isfinite(isolated).all()
    for level in [.90, .95, .99]:
        parts = components(loss, isolated, level)
        row = dict(case=case, level=level, days=loss.shape[1], replicates=count)
        for key, values in parts.items():
            row[key] = values[0]
            row[key + '_ref'] = values[1:].mean()
            row[key + '_gap'] = values[0] - values[1:].mean()
        assert abs(row['tail_gap'] - sum(row[key+'_gap'] for key in ['single','fixed','reorder'])) < 1e-10
        row['ratio'] = row['tail'] / row['tail_ref']
        row['rank_p'] = (1 + (parts['tail'][1:] >= parts['tail'][0]).sum()) / (count + 1)
        row['reference_se'] = parts['tail'][1:].std(ddof=1) / np.sqrt(count)
        row['maximum_day'] = loss[0].max()
        row['peak_fraction'] = loss[0].max() / ((1 - level) * loss.shape[1] * row['tail'])
        yield row


def deletion(case, smoke):
    with np.load(ROOT / 'results' / 'core' / (CORE[case] + '.npz')) as archive:
        count = 3 if smoke else len(archive['Lsh'])
        loss = np.vstack([archive['L'], archive['Lsh'][:count]])
    size = loss.shape[1]
    for width in (1, 7, 14):
        for start in range(3 if smoke else size - width + 1):
            retained = np.r_[0:start, start+width:size]
            sample = loss[:, retained]
            for level in [.95, .99]:
                scores = risk(sample, level)
                yield dict(case=case, level=level, width=width, start=start+1,
                           ratio=scores[0]/scores[1:].mean(), gap=scores[0]-scores[1:].mean())


def run(smoke=False, public=False):
    assert np.allclose(weights(np.array([4., 2., 2., 0.]), .625), [2/3,1/6,1/6,0])
    assert np.isclose(risk(np.array([4., 2., 2., 0.]), .625), 10/3)
    cases = [case for case in CORE if not public or case.startswith('US')]
    records = pd.DataFrame(row for case in cases for row in audit(case, smoke))
    windows = pd.DataFrame(row for case in cases for row in deletion(case, smoke))
    assert np.isfinite(windows[['ratio','gap']]).all().all()
    bounds = windows.groupby(['case','level','width']).agg(low=('ratio','min'), high=('ratio','max'),
                         positive=('gap', lambda values: (values > 0).sum()), total=('gap','size')).reset_index()
    print(records.loc[records.level==.95, ['case','tail','ratio','single_gap','fixed_gap','reorder_gap','overlap','rank_p']].round(6).to_string(index=False))
    print(bounds.loc[bounds.width==7].round(4).to_string(index=False))
    if not smoke:
        target = OUT / 'public_check' if public else OUT
        target.mkdir(exist_ok=True, parents=True)
        records.to_csv(target / 'tails.csv', index=False)
        bounds.to_csv(target / 'deletions.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--public', action='store_true')
    run(**vars(parser.parse_args()))
