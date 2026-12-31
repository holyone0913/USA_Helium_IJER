"""Manuscript Figs. 5 and 6: density, distance and geological region."""
from evaluate import O as src
from config import D as ROOT
ROOT.mkdir(parents=True,exist_ok=True)
font_choice='Times New Roman'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import FontProperties,findfont
import pandas as pd
import numpy as np
from PIL import Image
def read(name):
    return pd.read_csv(src/(name+'.csv'),dtype={'group':str,'area':str},float_precision='round_trip')
tbl=read('paired_bootstrap').query("scope=='primary' and area=='US' and weighting in ['sample','block']").copy()
assert len(tbl)==8 and tbl.n_valid.eq(5000).all()
np.testing.assert_allclose(tbl.tabicl-tbl.rf,tbl.delta,atol=1.e-13)
dens=read('density_contributions')
blk=read('by_block').query("eligible")
assert blk.n.sum()==dens.n.sum()==9337 and len(blk)==dens.blocks.sum()==267
assert list(dens.density)==['1-9','10-49','50-99','100+']
frac=blk.groupby('density').gain.sum().reindex(dens.density)/blk.gain.sum()
np.testing.assert_allclose(frac,dens.fraction_net_block_gain)
assert np.isclose(blk.gain.mean(),-tbl.query("weighting=='block' and metric=='mae_mol_pct'").delta.item())
top3=blk.nlargest(3,'gain')
assert top3.density.eq('1-9').sum()==2
three=top3.gain.sum()/blk.gain.sum()*100.
est=read('all_contrasts')
ci=read('paired_intervals').query("metric=='mae_mol_pct' and weight in ['sample','block']")
ev=est.merge(ci,on=['kind','group','weight'],validate='one_to_one')
np.testing.assert_allclose(ev.gain,ev.rf_mae_mol_pct-ev.icl_mae_mol_pct,atol=2.e-12)
assert ev.n_bootstrap.eq(5000).all()
regional=ev.query("kind=='G6'").copy()
reps=read('repeat_wins').query("kind=='G6'")
reg=regional.merge(reps,on=['kind','group','weight'],validate='one_to_one')
regb=reg.query("weight=='block'").sort_values('group')
assert regb.n.sum()==9337 and regb.splits.eq(50).all()
assert list(regb.lower_mae)==[38,39,36,40,21,26]
dist=ev.query("kind=='distance'")
combo=ev.query("kind in ['pooled_sparse','pooled_other']")
assert dist.n.sum()==combo.n.sum()==2*98664
BLUE='#356C95'
ORANGE='#CC642B'
TEAL='#268D81'
PALE='#88C8AD'
DARK='#183D56'
INK='#191919'
GREY='#666666'
W=178/25.4
if not any(f.name==font_choice for f in mpl.font_manager.fontManager.ttflist):
    font_choice='DejaVu Serif'
    print('Times New Roman not installed. Using DejaVu Serif; inspect label spacing.')
font=font_choice
mpl.rcParams.update({'font.family':font,'font.size':9.7,'axes.titlesize':10.6,
    'axes.labelsize':9.7,'xtick.labelsize':9,'ytick.labelsize':9.2,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#464646',
    'axes.linewidth':.6,'axes.labelcolor':INK,'axes.labelpad':3.2,'xtick.major.width':.55,
    'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'xtick.major.pad':2.8,'ytick.major.pad':2.8,'text.color':INK,
    'legend.frameon':False,'legend.fontsize':9.2,'axes.axisbelow':True,
    'pdf.fonttype':42,'ps.fonttype':42,'grid.linewidth':.48,'grid.color':'#dfdfdf',
    'axes.unicode_minus': True,'axes.titlepad':5.0,'savefig.facecolor':'white'})
def panel(ax,title,grid='y'):
    ax.set_title(title,loc='left')
    ax.grid(axis=grid)
def clean_tick(v,pos):
    return '0' if abs(v)<1.e-10 else f'{v:.2f}'.replace('-','\u2212')
def ticks(ax,which):
    getattr(ax,which+'axis').set_major_formatter(FuncFormatter(clean_tick))
def legend(fig,y):
    handles=[Line2D([0],[0],color=c,marker=m,ms=5,linewidth=1.1,
        markeredgecolor='white',markeredgewidth=.45,label=l) for c,m,l in
        [(BLUE,'o','Well-weighted'),(ORANGE,'D','Block-weighted')]]
    fig.legend(handles=handles,ncol=2,loc='lower center',bbox_to_anchor=(.5,y),
        borderaxespad=0,handlelength=1.9,handletextpad=.45,columnspacing=2.1)
def mark(ax,v,at,which,horiz=False):
    color,shape=(BLUE,'o') if which=='sample' else (ORANGE,'D')
    err=np.array([[v.gain-v.lower],[v.upper-v.gain]])
    kwargs=dict(fmt=shape,ms=5.0 if shape=='o' else 4.65,color=color,elinewidth=1.12,
                capsize=2.65,capthick=.85,mec='white',mew=.48,zorder=5)
    if horiz:ax.errorbar(v.gain,at,xerr=err,**kwargs)
    else:ax.errorbar(at,v.gain,yerr=err,**kwargs)
def point_panel(ax,sets,labels):
    for i,t in enumerate(sets):
        for off,k in [(-.115,'sample'),(.115,'block')]:
            r=t[t.weight==k]
            assert len(r)==1
            mark(ax,r.iloc[0],i+off,k)
    ax.axhline(0,color=GREY,lw=.85,ls=(0,(3,2)))
    ax.set_xlim(-.5,len(sets)-.5)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(-.033,.053)
    ax.set_yticks([-.02,0,.02,.04])
    ticks(ax,'y')
    ax.set_ylabel('MAE reduction (mol%)')
def export(fig,num):
    base=ROOT/f'Figure_{num}'
    fig.canvas.draw()
    box=fig.get_tightbbox(fig.canvas.get_renderer())
    print('Bounding box, margins (mm):',num,np.round(np.array([box.x0,box.y0,W-box.x1,fig.get_figheight()-box.y1])*25.4,2))
    fig.savefig(base.with_suffix('.pdf'),metadata={'Title':f'Figure {num}. US helium prediction'})
    fig.savefig(base.with_suffix('.tif'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    fig.savefig(base.with_suffix('.png'),dpi=400)
    fig.savefig(ROOT/f'Fig{num}_preview.png',dpi=164)
    with Image.open(base.with_suffix('.tif')) as im:
        assert min(im.info['dpi'])>599 and im.size[0]>=4200
    plt.close(fig)
def fig5():
    fig=plt.figure(figsize=(W,5.56))
    a,b,c,d=[fig.add_axes([x,y,.397,.320]) for y in [.614,.166] for x in [.100,.586]]
    x=np.arange(4)
    bins=['1–9','10–49','50–99','≥100']
    panel(a,'(a) Sampling distribution')
    for j,(k,label,col) in enumerate([('sample_weight','Wells',BLUE),('block_weight','Blocks',ORANGE)]):
        bars=a.bar(x+(j-.5)*.39,dens[k]*100,.365,color=col,label=label)
        a.bar_label(bars,fmt='%.1f',padding=1.7,fontsize=8.5)
    a.set_ylim(0,65)
    a.set_yticks([0,20,40,60])
    a.set_ylabel('Share of total (%)')
    a.legend(loc='upper center',ncols=1,handlelength=1.1,handletextpad=.4,borderpad=.1,
        labelspacing=.15,bbox_to_anchor=(.515,1.005),fontsize=8.5)
    panel(b,'(b) Contribution to MAE reduction')
    frac=dens.fraction_net_block_gain.to_numpy()*100
    b.bar(x,frac,.59,color=TEAL,zorder=2.1)
    for index,cls in enumerate(dens.density):
        part=100*top3[top3.density==cls].gain.sum()/blk.gain.sum()
        if part>0:
            b.bar(index,part,.59,color=DARK,zorder=2.2)
            b.text(index,part/2,f'{part:.1f}',va='center',ha='center',color='white',fontsize=8.2)
    for j,v in enumerate(frac):
        b.annotate(f'{v:.1f}'.replace('-','\u2212'),(j,max(v,0)),xytext=(0,2.3),textcoords='offset points',ha='center',fontsize=9)
    b.axhline(0,color='#666666',lw=.5,zorder=1.9)
    b.set_ylim(-6,91)
    b.set_yticks([0,20,40,60,80])
    b.set_ylabel('Share of net reduction (%)')
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=DARK,label='Three largest gains'),Patch(color=TEAL,label='Other blocks')],
             loc='upper right',fontsize=8.6,handlelength=1.1,handletextpad=.4,borderpad=.1,labelspacing=.3)
    for ax in [a,b]:
        ax.set_xlim(-.51,3.51)
        ax.set_xticks(x,bins)
        ax.set_xlabel('Wells per 100-km block')
    panel(c,'(c) Distance to the nearest training well')
    order=['0-10','10-25','25-50','50-75','75-100','100+']
    point_panel(c,[dist[dist.group==k] for k in order],['0–10','10–25','25–50','50–75','75–100','≥100'])
    c.tick_params(axis='x',labelsize=8.1)
    c.set_xlabel('Distance (km)')
    panel(d,'(d) Distance (km) by sampling density')
    point_panel(d,[combo[(combo.kind==g)&(combo.group==k)] for g in ['pooled_sparse','pooled_other']
        for k in ['under_50','at_least_50']],['<50','≥50','<50','≥50'])
    d.axvline(1.5,color='#aaa',linewidth=.6,ls=(0,(2,3)))
    for j,txt in enumerate(['1–9 per block','≥10 per block']):
        d.text(j*2+.5,-.173,txt,transform=d.get_xaxis_transform(),ha='center',va='top',fontsize=8.9)
    legend(fig,.018)
    export(fig,5)
def fig6():
    fig=plt.figure(figsize=(W,3.87))
    a,b,c=[fig.add_axes([x,.226,w,.695]) for x,w in [(.176,.342),(.55,.194),(.778,.194)]]
    for ax,t in [(a,'(a) Regional differences'),(b,'(b) Spatial blocks'),(c,'(c) Holdouts')]:
        panel(ax,t,'x')
        ax.set_ylim(5.57,-.57)
        ax.set_yticks(range(6))
        for y in np.arange(.5,5,.9999999):
            ax.axhline(y,color='#e8e8e8',lw=.47)
    a.set_yticklabels(['G1  Western and\ncentral Rockies','G2  Central Plains','G3  South and\nGulf Coast','G4  East','G5  Southwest','G6  Northern\nRockies'],fontsize=9.3)
    for tick in a.get_yticklabels():tick.set_multialignment('right')
    a.set_xlim(-.026,.070)
    a.set_xticks([-.02,0,.02,.04,.06])
    ticks(a,'x')
    a.axvline(0,color=GREY,ls=(0,(3,2)),lw=.9)
    a.set_xlabel('MAE reduction (mol%)')
    for j,g in enumerate('123456'):
        for k,dy in [('sample',-.151),('block',.151)]:
            t=reg[(reg.group==g)&(reg.weight==k)]
            assert len(t)==1
            mark(a,t.iloc[0],j+dy,k,True)
    for ax,key,total in [(b,'improved_blocks','blocks'),(c,'lower_mae','splits')]:
        vals=regb[key].to_numpy()
        den=regb[total].to_numpy()
        ax.barh(np.arange(6),np.full(6,100.),height=.52,color='#eef3f3',zorder=1)
        ax.barh(np.arange(6),100*vals/den,height=.52,color='#208579',zorder=2)
        for j,(n,t) in enumerate(zip(vals,den)):
            ax.text(50*n/t,j,f'{int(n)}/{int(t)}',ha='center',va='center',fontsize=9.1,
                    color='white',zorder=4)
        ax.set_xticks([0,50,100])
        ax.set_xlim(0,100)
        ax.tick_params(axis='y',left=False,labelleft=False)
        ax.axvline(50,ls=(0,(3,2)),color=GREY,lw=.75,zorder=1.5)
        ax.set_xlabel('Share improved (%)',fontsize=9.1)
    legend(fig,.018)
    export(fig,6)
if __name__=='__main__':
    print('Top three share:',three)
    fig5()
    fig6()
