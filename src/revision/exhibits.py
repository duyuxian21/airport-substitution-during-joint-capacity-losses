"""Render editable figures and tables directly from the published numerical results."""
from pathlib import Path
import calendar_exhibits
import agreement_exhibits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT/'article/revision/source'
OUT = ROOT/'results/revision'
FIG = PAPER/'figures'
TABLE = PAPER/'tables'
BASE = ROOT/'results/plotdata'
INK, BLUE, RUST, TEAL = '#253549','#246699','#b64922','#168178'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'pdf.fonttype':42,
                     'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#888888','axes.labelcolor':INK,'text.color':INK,
                     'legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':10})


def save(figure, name):
    figure.align_labels()
    for extension in ('pdf','svg'):
        figure.savefig(FIG/f'{name}.{extension}',bbox_inches='tight',pad_inches=.05)
    plt.close(figure)


def make_table(name, headings, rows):
    spec = 'l' + 'r'*(len(headings)-1)
    output = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}\toprule',
              ' & '.join(headings)+r'\\\midrule']
    for row in rows:
        assert len(row)==len(headings)
        output.append(' & '.join(row)+r'\\')
    output.append(r'\bottomrule\end{tabular*}')
    (TABLE/(name+'.tex')).write_text('\n'.join(output)+'\n',encoding='utf8')


def bold(value):
    return r'\textbf{'+value+'}'


def paired_axes():
    return plt.subplots(1,2,figsize=(7.2,2.7),layout='constrained')


def draw_tails():
    frame=pd.read_csv(OUT/'tails.csv')
    central=frame.query('level == .95').reset_index(drop=True)
    rows=[]
    for item in central.itertuples():
        rows.append([item.case, f'{item.frequency*100:.1f}',f'{item.frequency_ref*100:.1f}',
                     f'{item.tail*100:.3f}',f'{item.tail_ref*100:.3f}',bold(f'{item.ratio:.3f}')])
    make_table('risk',['Case','Days (recorded)','Days (shuffled)','Tail (recorded)','Tail (shuffled)','Ratio'],rows)
    rows=[]
    for item in central.itertuples():
        rows.append([item.case,f'{item.single_gap*100:.3f}',f'{item.fixed_gap*100:.3f}',
                     f'{item.reorder_gap*100:.3f}',f'{item.tail_gap*100:.3f}',bold(f'{100*item.reorder_gap/item.tail_gap:.1f}'),f'{100*item.overlap:.1f}'])
    make_table('dates',['Case',r'$\Delta G_1$',r'$\Delta G_2$',r'$\Delta G_3$','Total',r'Reselection (\%)',r'Shared (\%)'],rows)
    figure,axes=paired_axes()
    bins=pd.read_csv(BASE/'rho_bins.csv').query("kind=='any'")
    for (case,values),color,mark in zip(frame.groupby('case'),(INK,BLUE,RUST,TEAL),('o','s','D','^')):
        region,year=case.split()
        group=bins.loc[(bins.region==('cn' if region=='China' else 'us')) & (bins.year==int(year))].sort_values('d')
        axes[0].plot(group.d,group.lift,marker=mark,color=color,ms=4,label=case)
        axes[1].plot(values.level*100,values.ratio,marker=mark,color=color,ms=5)
    axes[0].axhline(1,ls=':',color=INK,lw=1)
    axes[0].set(xlabel='Pair distance (km)',ylabel='Joint frequency ratio',title='(a) Simultaneous shortfalls')
    axes[1].set(xlabel='Tail confidence level (%)',ylabel='Tail loss ratio',xticks=[90,95,99],title='(b) Recorded / shuffled')
    figure.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='outside lower center')
    save(figure,'timing')
    checks=pd.read_csv(OUT/'deletions.csv')
    figure,axes=paired_axes()
    for axis,level,label in zip(axes,(.95,.99),('(a) Worst 5%','(b) Worst 1%')):
        window=checks.loc[(checks.level==level)&(checks.width==7)]
        axis.axvline(1,ls='--',lw=1,color=INK)
        positions=np.arange(4)[::-1]
        axis.hlines(positions,window.low,window.high,color=BLUE,lw=2)
        axis.scatter(frame.loc[frame.level==level,'ratio'],positions,color=RUST,s=23,zorder=3)
        axis.set(yticks=positions,yticklabels=window.case,xlabel='Tail loss ratio',title=label,ylim=(-.45,3.45),xlim=(.72,2.0))
    save(figure,'deletion')
    rows=[]
    for (level,width),group in checks.groupby(['level','width']):
        rows.append([f'{100*level:.0f}',f'{width}',f'{group.low.min():.3f}',f'{group.high.max():.3f}',bold(str(group.positive.sum())),str(group.total.sum())])
    make_table('windows',[r'Level (\%)','Days omitted','Minimum','Maximum','Above one','Windows'],rows)


def geography():
    radius=pd.read_csv(BASE/'radius.csv').sort_values('r')
    figure,axes=paired_axes()
    for axis,measure,label in zip(axes,['mean','cvar0.95'],['(a) All days','(b) Worst 5%']):
        for tag,color,mark,series in [('obs',RUST,'o','Recorded dates'),('shf',BLUE,'s','Shuffled dates')]:
            axis.plot(radius.r,radius[measure+'_'+tag]*100,color=color,marker=mark,label=series,ms=4)
        axis.set(xlabel='Radius (km)',ylabel='Unserved demand (%)',title=label,xticks=[0,50,100,150,200])
    figure.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='outside lower center')
    save(figure,'reach')
    models=pd.read_csv(BASE/'model_table.csv')
    rows=[]
    for (region,year),group in models.groupby(['region','year']):
        group=group.set_index('model')
        result=group.loc[['BETA','SGAUSS','SGT'],'recover']*100
        rows.append([('China ' if region=='cn' else 'US ')+str(year),f"{group.at['IND','cvar95']*100:.3f}",
                     f"{group.at['OBS','cvar95']*100:.3f}"]+[bold(f'{value:.1f}') if value==result.max() else f'{value:.1f}' for value in result])
    make_table('models',['Case',r'Independent (\%)',r'Recorded (\%)',r'Uniform (\%)',r'Spatial (\%)',r'Regional (\%)'],rows)
    figure,axes=paired_axes()
    for axis,measure,title in zip(axes,['cnt99','near'],['(a) 99th percentile of daily counts','(b) Joint severe shortfalls']):
        values=models.pivot_table(index=['region','year'],columns='model',values=measure)
        axis.axhline(1,color=INK,lw=1,ls='--')
        for offset,method,color,label,marker in zip([-.20,0,.20],['BETA','SGAUSS','SGT'],[INK,BLUE,RUST],['Uniform','Spatial','Regional'],['o','s','^']):
            axis.scatter(np.arange(4)+offset,values[method]/values.OBS,color=color,marker=marker,label=label,s=36)
        axis.set(xticks=range(4),xticklabels=['China\n2024','China\n2025','US\n2024','US\n2025'],ylabel='Model / recorded',title=title,xlim=(-.5,3.5))
    figure.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='outside lower center')
    save(figure,'calibration')


def contract_budgets():
    figure, axes = paired_axes()
    styles = [('Routes', INK, 'o'), ('Spare', BLUE, 'D'), ('Normal', RUST, '^'), ('Joint', TEAL, 's')]
    for axis, country in zip(axes, ['China', 'US']):
        policies = pd.read_csv(OUT / f'agreements_{country}.csv')
        sample = policies.loc[(policies.test == 2025) & policies.agreements.le(10)]
        data = sample.pivot(index='agreements', columns='rule', values='share') * 100
        for label, colour, marker in styles:
            axis.plot(data.index, data[label], color=colour, marker=marker, markersize=4,
                      linewidth=1.3, markerfacecolor='white', label=label)
        axis.set(title=country + ' 2025', xticks=data.index, xlabel='Bilateral agreements',
                 ylabel='Share of full gain (%)', ylim=(0,100), xlim=(.4,10.6))
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='outside lower center')
    save(figure, 'contracts')


def portfolios():
    original=pd.read_csv(ROOT/'results/benchmark/bench_full.csv')
    extension=pd.read_csv(OUT/'selection.csv')
    joined=original.merge(extension,on=['kind','seed'],validate='one_to_one')
    assert len(joined)==1200
    groups={'FLOW':'Path demand','FV':'Independent restoration','CIM':'Correlation removal',
            'RBIM':'Isolated loss','Partial':'Partial restoration','Full':'Full restoration',
            'Area':'Recovery area','Stage':'Smaller of two gains','EAS':'Mean allocation',
            'TI_IND':'Independent tail allocation','TI':'Tail allocation','Fixed':'Fixed tail dates',
            'Singleton':'Recomputed tail','Sequential':'Sequential selection'}
    averages=pd.DataFrame({label:[joined[f'eff_{name}_k{budget}'].mean()*100 for budget in (1,2,3)] for name,label in groups.items()}).T
    rows=[]
    for name,row in averages.iterrows():
        rows.append([name]+[bold(f'{number:.2f}') if np.isclose(number,averages[column].max()) else f'{number:.2f}' for column,number in row.items()])
    make_table('enumeration',['Selection criterion','One site','Two sites','Three sites'],rows)
    records=[]
    for quantity in ['Fixed','TI','Area','Singleton','Stage']:
        for budget in [2,3]:
            change=100*(joined[f'eff_Sequential_k{budget}']-joined[f'eff_{quantity}_k{budget}'])
            samples=change.groupby(joined.seed).mean().to_numpy()
            rng=np.random.default_rng(100+budget)
            bounds=np.quantile(samples[rng.integers(len(samples),size=(5000,len(samples)))].mean(1),[.025,.975])
            records.append(dict(rule=groups[quantity],budget=budget,gain=change.mean(),low=bounds[0],high=bounds[1],wins=(change>1e-9).sum(),ties=(abs(change)<=1e-9).sum()))
    differences=pd.DataFrame(records)
    print(differences.round(3).to_string(index=False))
    figure,axes=plt.subplots(1,2,figsize=(7.25,2.65),sharey=True,layout='constrained')
    for axis,budget in zip(axes,[2,3]):
        part=differences[differences.budget==budget].iloc[::-1]
        positions=np.arange(len(part))
        axis.barh(positions,part.wins/12,color=BLUE,height=.55)
        axis.barh(positions,part.ties/12,left=part.wins/12,color='#d8e1e9',height=.55)
        axis.barh(positions,(1200-part.wins-part.ties)/12,left=(part.wins+part.ties)/12,color=RUST,height=.55)
        axis.set(yticks=positions,yticklabels=part.rule,xlim=(0,100),xticks=[0,25,50,75,100],
                 xlabel='Instances (%)',title='Two sites' if budget==2 else 'Three sites')
    figure.legend([axis.containers[index] for index in range(3)],['Higher gain','Equal gain','Lower gain'],ncol=3,loc='outside lower center')
    save(figure,'paired')
    make_table('contrasts',['Comparison','Sites','Gain','Lower','Upper','Wins','Ties'],[[row.rule,str(row.budget),bold(f'{row.gain:.3f}'),f'{row.low:.3f}',f'{row.high:.3f}',str(row.wins),str(row.ties)] for row in differences.itertuples()])
    transfer=pd.concat([pd.read_csv(OUT/f'transfer_{country}.csv') for country in ['China','US']])
    assert len(transfer)==1296
    primary=transfer.query('level==.90 and fraction==.5')
    cells=primary.pivot_table(index='rule',columns=['country','train'],values='reduction')*100
    print(cells.round(2).to_string())
    make_table('transfer',['Selection criterion','China forward','China reverse','US forward','US reverse'],[[label]+[bold(f'{value:.2f}') if np.isclose(value,cells[key].max()) else f'{value:.2f}' for key,value in row.items()] for label,row in cells.iterrows()])
    figure,axes=plt.subplots(2,2,figsize=(7.2,3.85),height_ratios=(2,1),sharex='col',layout='constrained')
    for column,country in enumerate(['China','US']):
        axis=axes[0,column]
        values=primary.query('country==@country and train==2024').pivot(index='budget',columns='rule',values='reduction')*100
        for method,marker,color in [('Incidence','D',INK),('Reselected dates','s',RUST)]:
            axis.plot(values.index,values[method],marker=marker,color=color,ms=4,label=method)
        axis.set(title=country,ylabel='Reduction (%)',ylim=(-3,62))
        lower=axes[1,column]
        lower.axhline(0,lw=.7,color=INK)
        lower.bar(values.index,values['Reselected dates']-values['Mean relief'],width=1.5,color=TEAL)
        lower.set(xticks=values.index,xlabel='Protected airports',ylabel='Difference\n(points)',ylim=(-1.6,3.9))
        lower.set_ylim(min(-1.6,(values['Reselected dates']-values['Mean relief']).min()-.4),max(3.9,(values['Reselected dates']-values['Mean relief']).max()+.4))
    figure.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc='outside lower center')
    save(figure,'transfer')
    scenario=transfer.query('train==2024').pivot_table(index=['country','level','fraction'],columns='rule',values='reduction')*100
    rows=[]
    for (country,level,fraction),row in scenario.iterrows():
        values=row[['Mean relief','Tail allocation','Fixed dates','Reselected dates']]
        rows.append([country,f'{level*100:.0f}',f'{fraction*100:.0f}']+[bold(f'{value:.2f}') if np.isclose(value,values.max()) else f'{value:.2f}' for value in values])
    make_table('intensity',['Country',r'Level (\%)',r'Relief (\%)','Mean','Allocation','Fixed','Reselected'],rows)


if __name__=='__main__':
    for directory in [FIG,TABLE]:
        directory.mkdir(parents=True,exist_ok=True)
    draw_tails()
    geography()
    portfolios()
    calendar_exhibits.render(OUT,make_table,bold)
    agreement_exhibits.render(OUT,make_table,bold)
    contract_budgets()
