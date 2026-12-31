"""Build the supplementary allocation comparison from the matched v17 experiment."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import O as DATA, D as OUT
MODELS = ['RF','CatBoost','TabICLv2']
RULES = ['National','Hybrid','Regional']
COLORS = ['#356C95','#1A8579','#CC642B']
INK = '#191919'

def read(name):
    return pd.read_csv(DATA/('three_'+name+'.csv'),float_precision='round_trip')

def inspect():
    z=read('rankings').query("design=='oob50'").set_index(['model','strategy'])
    s=read('split_rankings')
    assert z.shape[0]==9 and z.k.eq(934).all()
    assert s.shape[0]==450 and s.groupby('design').k.nunique().eq(1).all()
    assert s.groupby(['model','strategy']).design.nunique().eq(50).all()
    assert z.hits.add(z.misses).eq(934).all()
    diffs={}
    for k in ['hits','hit_cells50']:
        w=s.pivot(index='design',columns=['strategy','model'],values=k)
        diffs[k]=(w.Hybrid-w.National)[MODELS]
        for m in MODELS:
            u=z.loc[(m,'National'),k]
            v=z.loc[(m,'Hybrid'),k]
            d=diffs[k][m]
            print(k,m,u,v,v-u,round(100*(v/u-1),1),'lower/same/higher:', (d<0).sum(), (d==0).sum(), (d>0).sum())
    assert (diffs['hit_cells50']>0).sum().tolist()==[43,45,42]
    assert (diffs['hits']<0).sum().tolist()==[50,49,49]
    return z,diffs

def plot():
    z,diffs=inspect()
    mpl.rcParams.update({'font.family':('Times New Roman' if any(f.name=='Times New Roman' for f in mpl.font_manager.fontManager.ttflist) else 'DejaVu Serif'),'font.size':9.7,'axes.titlesize':10.7,
        'axes.labelsize':9.7,'xtick.labelsize':9.15,'ytick.labelsize':9.2,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#464646','axes.linewidth':.6,
        'axes.labelcolor':INK,'axes.labelpad':3.2,'xtick.major.width':.55,'ytick.major.width':.55,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.8,'ytick.major.pad':2.8,
        'text.color':INK,'legend.frameon':False,'legend.fontsize':9.6,'axes.axisbelow':True,
        'pdf.fonttype':42,'ps.fonttype':42,'grid.linewidth':.48,'grid.color':'#dfdfdf',
        'axes.titlepad':5.0,'savefig.facecolor':'white'})
    f=plt.figure(figsize=(178/25.4,5.8))
    x=np.arange(3)
    for i,key in enumerate(['hits','hit_cells50']):
        left=[.094,.576][i]
        ax=f.add_axes([left,.566,.409,.367])
        ax.set_title(['(a) High-He wells identified','(b) 50 km cells with a hit'][i],loc='left')
        ax.grid(axis='y')
        ax.set(xticks=x,xticklabels=RULES,xlim=(-.51,2.51),ylim=(0,[1000,89][i]))
        ax.set_yticks(np.arange(0,[1001,81][i],[200,20][i]))
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
        ax.set_ylabel(['Number of wells','Number of cells'][i])
        for j,(m,c) in enumerate(zip(MODELS,COLORS)):
            bars=ax.bar(x+.265*(j-1),z.loc[m].loc[RULES,key],width=.244,color=c)
            ax.bar_label(bars,padding=1.55,fontsize=8.55,fmt='%d')
        bx=f.add_axes([left,.073,.409,.365])
        bx.set_title(['(c) Change in hits per holdout','(d) Change in cells per holdout'][i],loc='left')
        bx.set(xticks=x,xticklabels=MODELS,xlim=(-.53,2.53))
        bx.set_ylim([(-41,6),(-6,13)][i])
        bx.set_yticks([range(-40,6,5),range(-6,13,2)][i])
        bx.set_ylabel('Hybrid minus national')
        bx.grid(axis='y')
        bx.axhline(0,ls='--',lw=.8,color='#555555')
        for j,(m,c) in enumerate(zip(MODELS,COLORS)):
            vals=diffs[key][m]
            # Spread exact ties horizontally, with no vertical perturbation.
            for val,n in vals.value_counts().items():
                xpos=j+(np.arange(n)-(n-1)/2)*.072
                bx.scatter(xpos,np.full(n,val),s=10.1 if i==0 else 16,facecolor=c,linewidths=.32,
                           edgecolors='white',zorder=3)
    f.legend(handles=[Patch(color=c,label=m) for c,m in zip(COLORS,MODELS)],
             ncols=3,loc='center',bbox_to_anchor=(.53,.505),handlelength=1.1,
             handletextpad=.5,columnspacing=1.65)
    f.canvas.draw()
    box=f.get_tightbbox(f.canvas.get_renderer())
    assert box.x0>0 and box.y0>0 and box.x1<f.get_figwidth() and box.y1<f.get_figheight(),box
    f.savefig(OUT/'Fig_A6_preview.png',dpi=160)
    f.savefig(OUT/'Figure_A6.png',dpi=450)
    f.savefig(OUT/'Figure_A6.pdf',dpi=600)
    f.savefig(OUT/'Figure_A6.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)

if __name__=='__main__':
    plot()
