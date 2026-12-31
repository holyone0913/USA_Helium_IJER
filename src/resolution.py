"""Sensitivity plots for the same pooled predictions and selections."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D

from evaluate import O as folder
font = 'Times New Roman'
if not any(f.name==font for f in mpl.font_manager.fontManager.ttflist): font='DejaVu Serif'
blue, orange, teal, grey = '#356C95','#CC642B','#208579','#A4B3C0'
mpl.rcParams.update({'font.family':font,'font.size':10,'axes.titlesize':11,
    'axes.labelsize':9.7,'xtick.labelsize':9.8,'ytick.labelsize':9.8,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#464646',
    'axes.linewidth':.6,'axes.labelpad':3.2,'xtick.major.width':.55,'ytick.major.width':.55,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.8,'ytick.major.pad':2.8,
    'text.color':'#191919','legend.frameon':True,'legend.facecolor':'white','legend.edgecolor':'none','legend.framealpha':1.0,'legend.fontsize':9.8,
    'axes.axisbelow':True,'pdf.fonttype':42,'grid.linewidth':.48,'grid.color':'#dfdfdf'})
sizes = [100,50,25]
labels = [f'{g} km' for g in sizes]
x = np.arange(3)


def draw(m,export):
    def data(tag):
        t = pd.read_csv(folder/(tag+'.csv'))
        return t.loc[t.model==m].set_index('grid_km')
    pooled = data('pooled').loc[sizes]
    repeat = data('holdout_summary').loc[sizes]
    regions = data('regions')
    offsets = data('grid_origin')
    fig = plt.figure(figsize=(10.4,4.65))
    a,b,c,d = [fig.add_axes([left,bottom,.437,.377])
               for bottom in [.551,.059] for left in [.058,.555]]
    for axis,title in zip([a,b,c,d],['(a) Cells with a high-He hit','(b) Hybrid vs. national in 50 holdouts',
                                      '(c) Change in coverage by region','(d) Sensitivity to grid origin']):
        axis.set_title(title,loc='left',pad=4)
        axis.grid(axis='y')
        axis.set_xticks(x,labels)
        axis.tick_params(axis='x',length=0,pad=3)
    for k,(label,color) in enumerate([('National',blue),('Hybrid',teal)]):
        bars=a.bar(x+(k-.5)*.35,pooled[label],width=.34,color=color,label=label)
        a.bar_label(bars,fontsize=9.8,padding=1.3)
    a.set(ylim=(0,130),ylabel='Number of cells')
    a.yaxis.set_major_locator(MultipleLocator(25))
    a.legend(loc='upper left',ncol=2,handlelength=1.1,handletextpad=.4,borderaxespad=.08,columnspacing=.9,borderpad=.22)
    for j,(name,legend,color) in enumerate([('wins','More',teal),('ties','Equal',grey),('losses','Fewer',orange)]):
        v = repeat[name].to_numpy()
        bars=b.bar(x+(j-1)*.255,v,width=.246,color=color,label=legend)
        b.bar_label(bars,fontsize=9.8,padding=1.3)
    b.set(ylim=(0,58),ylabel='Number of holdouts')
    b.set_yticks(np.arange(0,51,10))
    b.legend(loc='upper center',ncol=3,handlelength=1,handletextpad=.38,columnspacing=.9,
             borderaxespad=.09,borderpad=.3)
    idx = np.arange(6)
    for k,(s,color) in enumerate(zip(sizes,[blue,orange,teal])):
        dif=regions.loc[s].sort_values('region').delta.to_numpy()
        c.bar(idx+(k-1)*.254,dif,width=.245,color=color,label=labels[k])
        for xx,yy in zip(idx+(k-1)*.254,dif):
            c.text(xx, yy+(.48 if yy>=0 else -.48), str(yy).replace('-','−'), va='bottom' if yy>=0 else 'top', ha='center',fontsize=8.65)
    c.set_xticks(idx,[f'G{n}' for n in range(1,7)])
    c.axhline(0,c='#444444',lw=.62)
    c.set(ylabel='Net change in cells',ylim=(-31,27) if m=='TabICLv2' else (-6,19))
    c.yaxis.set_major_locator(MultipleLocator(10 if m=='TabICLv2' else 5))
    c.legend(loc='upper center',ncol=3,handlelength=.94,handletextpad=.36,columnspacing=.78,
             borderaxespad=.10,borderpad=.3)
    for j,s in enumerate(sizes):
        g=offsets.loc[s].delta
        assert g.iloc[0]==pooled.loc[s,'delta'] and len(g)==100
        lo,hi=g.min(),g.max()
        d.vlines(j-.058,lo,hi,lw=1.25,color=blue)
        d.plot([j-.058]*2,[lo,hi],'_',ms=8,c=blue)
        d.plot(j-.058,g.median(),'o',color=blue,ms=5)
        d.plot(j+.058,g.iloc[0],marker='D',ms=4.7,c=orange)
        d.text(j+.161,g.iloc[0],f'+{g.iloc[0]}',va='center',color='#994316',fontsize=9.2)
    d.set(xlim=(-.39,2.51),ylim=(0,22 if m=='TabICLv2' else 33),ylabel='Net change in cells')
    d.set_yticks(np.arange(0,21 if m=='TabICLv2' else 26,5))
    d.legend(handles=[Line2D([],[],c=blue,marker='o',ms=4.2,lw=1.1,label='Median and range'),
                      Line2D([],[],c=orange,marker='D',ms=4.3,lw=0,label='Original grid')],
             loc='upper center',ncol=2,columnspacing=.85,handlelength=1.25,
             handletextpad=.4,borderaxespad=.08,borderpad=.3)
    export(fig,'A2')


if __name__=='__main__':
    from figures import export
    draw('TabICLv2',export)
