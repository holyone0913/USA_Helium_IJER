from config import O, D
import pandas as pd
def f(name):return pd.read_csv(O/(name+'.csv'))
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

I,A,B,Y = "helium_record_id","api10","spatial_block_id","log10_helium_mol_percent"
M = ["RF","TabICLv2","RF20"]
F = [5,10,15,20]
BLUE, ORANGE, INK = "#356C95","#CC642B","#191919"

def plot(pooled,counts,out):
    mpl.rcParams.update({'font.family':['Times New Roman' if any(ff.name=='Times New Roman' for ff in mpl.font_manager.fontManager.ttflist) else 'DejaVu Serif'],'font.size':9.7,'axes.titlesize':10.6,
        'axes.labelsize':9.7,'xtick.labelsize':9,'ytick.labelsize':9.2,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#464646','axes.linewidth':.6,
        'axes.labelcolor':INK,'axes.labelpad':3.2,'xtick.major.width':.55,'ytick.major.width':.55,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.8,'ytick.major.pad':2.8,
        'text.color':INK,'legend.frameon':False,'legend.fontsize':9.2,'axes.axisbelow':True,
        'pdf.fonttype':42,'ps.fonttype':42,'grid.linewidth':.48,'grid.color':'#dfdfdf',
        'axes.titlepad':5.0,'savefig.facecolor':'white'})
    f=plt.figure(figsize=(178/25.4,4.93))
    x=np.arange(4)
    for i,key in enumerate(['hits','hit_blocks']):
        left=[.101,.586][i]
        a=f.add_axes([left,.595,.393,.329])
        a.set_title(['(a) High-He wells identified','(b) Blocks with at least one hit'][i],loc='left')
        a.grid(axis='y')
        for j,(k,color) in enumerate(zip(M,[BLUE,ORANGE])):
            bars=a.bar(x+(j-.5)*.395,pooled.loc[k][key].values,.37,color=color,label=k)
            labels=a.bar_label(bars,padding=1.25,fontsize=8.55,fmt=lambda z:f'{z:,.0f}')
            if i==0:
                for t in labels[2:]:
                    t.set_position(((j-.5)*3.8,1.25))
        a.set_xticks(x,[str(k)+'%' for k in F])
        a.set_xlim(-.54,3.54)
        a.set_ylabel(['Number of wells','Number of blocks'][i])
        a.set_ylim(0,[2160,49][i])
        a.set_yticks(np.arange(0,2100,500) if not i else np.arange(0,46,10))
        a.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
        a.legend(loc='upper left',fontsize=9.0,handlelength=1.05,handletextpad=.42,borderpad=.13,labelspacing=.18)
        ax=f.add_axes([left,.148,.393,.31])
        ax.set_title(['(c) Within-holdout comparison: hits','(d) Within-holdout comparison: blocks'][i],loc='left')
        ax.set_xticks(x,[str(k)+'%' for k in F])
        ax.set_xlabel('Fraction selected')
        ax.grid(axis='y')
        ax.set_ylabel('Number of holdouts')
        ax.set(ylim=(0,51),yticks=range(0,51,10),xlim=(-.54,3.54))
        prev=np.zeros(4)
        for name,color in zip(['RF','equal','TabICLv2'],[BLUE,'#e1e4e6',ORANGE]):
            val=counts[counts.metric==key][name].values
            ax.bar(x,val,bottom=prev,color=color,width=.64)
            for n,yy,h in zip(x,prev,val):
                if not h:
                    continue
                ax.text(n,yy+.5*h,str(h),color=INK if name=='equal' else 'white',
                        fontsize=7.0 if h<4 else 9.15,ha='center',va='center')
            prev+=val
    f.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip([BLUE,'#e1e4e6',ORANGE],
             ['RF higher','Equal','TabICLv2 higher'])],ncols=3,loc='lower center',
             bbox_to_anchor=(.528,.001),handlelength=1.15,handletextpad=.5,columnspacing=1.6)
    f.canvas.draw()
    box=f.get_tightbbox(f.canvas.get_renderer())
    assert box.x0>0 and box.y0>0 and box.x1<f.get_figwidth() and box.y1<f.get_figheight(),box
    f.savefig(out/'Fig9_preview.png',dpi=165)
    f.savefig(out/'Figure_9.png',dpi=400)
    f.savefig(out/'Figure_9.pdf',dpi=500)
    f.savefig(out/'Figure_9.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)


if __name__=='__main__':
    sel=f('selection')
    pool=sel[sel['case']=='C'].set_index(['model','pct']).sort_index()
    v=f('selection_repeat')
    counts=v[v['case']=='C'][['metric','pct','wins','ties','losses']].rename(columns={'wins':'TabICLv2','ties':'equal','losses':'RF'})
    plot(pool,counts,D)
