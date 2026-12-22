"""Paired calendar summaries from saved optimisation outputs."""
import numpy as np
import pandas as pd


def summaries(out):
    tails = pd.read_csv(out/'tails.csv').query('level==.95').set_index('case')
    estimates = []
    for case in tails.index:
        frame = pd.read_csv(out/('paired_'+case.replace(' ','_')+'.csv'))
        assert frame['case'].eq(case).all() and list(frame.draw)==list(range(21))
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        np.testing.assert_allclose(frame.without-frame.access,frame.benefit,atol=1e-10)
        np.testing.assert_allclose(frame.gross-frame.displacement,frame.benefit,atol=1e-10)
        observed = frame.iloc[0]
        draws = frame.iloc[1:]
        assert np.isclose(observed.access,tails.loc[case,'tail'])
        retained = 100*observed.benefit/draws.benefit.mean()
        alternate = observed.access/draws.rotated.mean()
        point = draws.benefit*100
        estimates.append(dict(case=case,without=100*observed.without,access=100*observed.access,
                              fixed=100*observed.gross,offset=100*observed.displacement,
                              net=100*observed.benefit,reference=point.mean(),se=point.sem(),
                              retained=retained,share=100*observed.displacement/observed.gross,
                              permuted=tails.loc[case,'ratio'],rotation=alternate,
                              rotation_se=100*draws.rotated.sem(),rotation_mean=100*draws.rotated.mean(),
                              rotation_count=int((draws.rotated<observed.access).sum()),
                              larger=int((point>100*observed.benefit).sum())))
    return pd.DataFrame(estimates)


def render(out,table,bold):
    frame=summaries(out)
    print(frame.round(5).to_string(index=False))
    rows=[]
    checks=[]
    for row in frame.itertuples():
        rows.append([row.case,f'{row.without:.3f}',f'{row.access:.3f}',f'{row.fixed:.3f}',f'{row.offset:.3f}',
                     bold(f'{row.net:.3f}'),f'{row.reference:.3f}',f'{row.retained:.1f}'])
        checks.append([row.case,f'{row.se:.4f}',f'{row.larger}/20',f'{row.permuted:.3f}',
                       bold(f'{row.rotation:.3f}'),f'{row.rotation_se:.4f}',f'{row.rotation_count}/20'])
    table('credit',['Case','0 km','100 km','Fixed','Offset','Net','Shuffled',r'Retained (\%)'],rows)
    table('rotation',['Case','Gain error','Higher gains','Shuffled','Rotated','Loss error','Lower losses'],checks)


if __name__=='__main__':
    from pathlib import Path
    print(summaries(Path(__file__).resolve().parents[2]/'results/revision').round(5).to_string(index=False))
