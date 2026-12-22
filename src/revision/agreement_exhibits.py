"""Tables for calendar dependence and cross-year agreement screens."""
import numpy as np
import pandas as pd


def summary(folder, country):
    neighbourhoods = pd.read_csv(folder/f'neighbours_{country}.csv')
    weeks = pd.read_csv(folder/f'weeks_{country}.csv').set_index('case')
    agreements = pd.read_csv(folder/f'agreements_{country}.csv')
    output = []
    for case, block in neighbourhoods.groupby('case'):
        year = int(case.split()[-1])
        values = block.pivot(index='draw', columns='calendar', values='benefit')
        change = values.independent - values.local
        original = values.recorded.iloc[0]
        calendar = agreements[agreements.test == year]
        np.testing.assert_allclose(calendar.maximum, original, atol=1e-8)
        np.testing.assert_allclose(calendar.share, calendar.gain/original, atol=1e-8)
        assert change.count() == 20 and len(calendar) == 18
        assert weeks.loc[case,'valid'] == weeks.loc[case,'windows']
        output.append(dict(case=case, original=100*original, independent=100*values.independent.mean(),
                           local=100*values.local.mean(), gap=100*change.mean(), error=100*change.sem(),
                           lower=int((change > 0).sum()), fraction=100*change.mean()/(values.independent.mean()-original),
                           single=100*calendar.query("rule=='Single'").share.item(),
                           monitored=100*calendar.query("rule=='Monitored'").share.item(),
                           low=100*weeks.loc[case,'low'], high=100*weeks.loc[case,'high'],
                           below=int(weeks.loc[case,'below']), windows=int(weeks.loc[case,'windows'])))
    return pd.DataFrame(output)


def render(folder, table, bold):
    countries = ['China','US']
    frame = pd.concat([summary(folder,country) for country in countries], ignore_index=True)
    print(frame.round(4).to_string(index=False))
    rows = [[row.case, f'{row.independent:.3f}', bold(f'{row.local:.3f}'), f'{row.original:.3f}',
             f'{row.gap:.3f}', f'{row.error:.3f}', f'{row.lower}/20'] for row in frame.itertuples()]
    table('neighbours',['Case','Independent','Local','Recorded','Decrease','Standard error','Lower gains'],rows)
    rows = [[row.case,f'{row.low:.1f}',f'{row.high:.1f}',f'{row.below}/{row.windows}',
             bold(f'{row.single:.1f}'),f'{row.monitored:.1f}'] for row in frame.itertuples()]
    table('access',['Case','Minimum','Maximum','Below mean','One endpoint','Monitored'],rows)
    rows = []
    for country in countries:
        data = pd.read_csv(folder/f'agreements_{country}.csv')
        for test in [2025,2024]:
            policies = data.loc[(data.test == test) & data.agreements.le(10)]
            matrix = policies.pivot(index='rule', columns='agreements', values='share')*100
            for rule in ['Routes','Spare','Normal','Joint']:
                values = matrix.loc[rule]
                entries = [bold(f'{value:.1f}') if np.isclose(value,matrix[budget].max(),rtol=0,atol=1e-7)
                           else f'{value:.1f}' for budget,value in values.items()]
                rows.append([country+' '+str(test) if rule == 'Routes' else '',rule,*entries])
    table('agreements',['Test calendar','Criterion','One','Three','Five','Ten'],rows)


if __name__ == '__main__':
    from exhibits import OUT, TABLE, make_table, bold
    TABLE.mkdir(parents=True, exist_ok=True)
    render(OUT,make_table,bold)
