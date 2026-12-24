"""Draw the eight IJER figures after running evaluate.py."""
from pathlib import Path
import sys, os
import numpy as np
import pandas as pd
from evaluate import ROOT, O, B, models, regions, save as out
D=O/'figures'
D.mkdir(parents=True,exist_ok=True)
V=ROOT/'data/maps'
def read(name):
    return pd.read_csv(O/(name+'.csv'),float_precision='round_trip')
font_choice='Times New Roman'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullLocator
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import Normalize,BoundaryNorm,ListedColormap,LogNorm
from matplotlib.font_manager import findfont,FontProperties
BLUE='#356C95';ORANGE='#CC642B';TEAL='#208579';DARK='#183D56'
GREY='#656565';INK='#191919';RED='#b43636';W=178/25.4
if not any(f.name==font_choice for f in mpl.font_manager.fontManager.ttflist):
    font_choice='DejaVu Serif'
    print('Times New Roman not installed. Using DejaVu Serif; inspect label spacing.')
mpl.rcParams.update({'font.family':font_choice,'font.size':9.7,'axes.titlesize':10.6,'axes.labelsize':9.7,
    'xtick.labelsize':9,'ytick.labelsize':9.2,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#464646','axes.linewidth':.6,'axes.labelcolor':INK,'axes.labelpad':3.2,
    'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'xtick.major.pad':2.8,'ytick.major.pad':2.8,'text.color':INK,'legend.frameon':False,
    'legend.fontsize':9.2,'axes.axisbelow':True,'pdf.fonttype':42,'ps.fonttype':42,
    'grid.linewidth':.48,'grid.color':'#dfdfdf','axes.unicode_minus':True,
    'axes.titlepad':5.0,'savefig.facecolor':'white','hatch.linewidth':.35,
    'mathtext.fontset':'custom','mathtext.rm':font_choice,'mathtext.it':font_choice+':italic',
    'mathtext.bf':font_choice+':bold','mathtext.default':'rm','mathtext.fallback':None})
# Typeset ordinary TNR digits on separate baselines, without Unicode script glyphs.
R2=r'$\mathrm{R}^{\mathrm{2}}$'
LOG10=r'$\mathrm{log}_{\mathrm{10}}$'
BOLD_LOG10=r'$\mathbf{log}_{\mathbf{10}}$'
def output(f,n):
    # Check layout in physical units before export.
    f.canvas.draw()
    bb=f.get_tightbbox(f.canvas.get_renderer())
    margin=np.array([bb.x0,bb.y0,W-bb.x1,f.get_figheight()-bb.y1])*25.4
    print('Fig',n,'margins:',margin.round(1),flush=True)
    f.savefig(D/f'Fig{n}_preview.png',dpi=160)
    if '--draft' not in sys.argv:
        f.savefig(D/f'Figure_{n}.pdf',dpi=500,metadata={'Title':f'Figure {n}. Natural helium prediction'})
        f.savefig(D/f'Figure_{n}.png',dpi=400)
        f.savefig(D/f'Figure_{n}.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
def title(a,txt,axis=None):
    a.set_title(txt,loc='left')
    if axis:a.grid(axis=axis)
def simple(x,pos=None):
    return f'{x:g}'.replace('-','−')
def frame(ax):
    ax.set(xlim=(-2460,2340),ylim=(180,3260),aspect='equal')
    ax.axis('off')
def us(ax,shade='#f7f8f9',line='#90989d',lw=.32):
    frame(ax)
    for p in states:ax.fill(*p.T,color=shade,linewidth=0,zorder=-4)
    ax.add_collection(LineCollection(states,color=line,lw=lw,zorder=1.2))
    ax.add_collection(LineCollection(shore,color='#737e83',lw=.46,zorder=1.3))
def scale(ax,x=-2210,y=485):
    ax.plot([x,x+500],[y,y],lw=1,color=INK,zorder=8,marker='|',mew=.75,ms=4)
    ax.text(x+250,y+55,'500 km',ha='center',va='bottom',fontsize=8.0,zorder=8)
def field(a,ix,fc,edge='white',hatch=None,lw=.25):
    for p in ix.itertuples():
        a.add_patch(Rectangle((p.grid_x*100,p.grid_y*100),100,100,facecolor=fc(p),
            edgecolor=edge,lw=lw,hatch=hatch,zorder=1))
def bar(f,box,cmap,norm,ticks,lab,marks=None,extend='neither'):
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cmap,norm=norm),cax=f.add_axes(box),orientation='horizontal',
        ticks=ticks,extend=extend,extendfrac=.04)
    cb.ax.xaxis.set_minor_locator(NullLocator())
    if marks:cb.ax.set_xticklabels(marks)
    else:cb.ax.xaxis.set_major_formatter(FuncFormatter(simple))
    cb.ax.tick_params(labelsize=8.7,pad=1.3,length=2.8)
    cb.outline.set_linewidth(.4)
    if lab:cb.set_label(lab,labelpad=1.8,fontsize=9.2)
def legend(f,keys,y=.004,x=.5,cols=None,size=9.4,space=1.5):
    return f.legend(handles=keys,ncol=cols or len(keys),loc='lower center',bbox_to_anchor=(x,y),
        handlelength=1.25,borderaxespad=0,handletextpad=.4,columnspacing=space,fontsize=size)
def key(name,col,m='o',s=5):
    return Line2D([],[],color=col,label=name,marker=m,ls='',ms=s,mew=.35,mec='white')
def pp(code):
    z=np.load(V/'borders.npz')
    return [z[k] for k in z.files if k.startswith(code)]
states=pp('state');shore=pp('shore')
d=read('map_samples');g=read('primary');b=read('cells')
cols=[BLUE,ORANGE]
rcols=['#4776B7','#D88B32','#298C66','#8657A3','#C7455B','#23A6B4']
def fig1():
    f=plt.figure(figsize=(W,3.04))
    a,c=[f.add_axes([x,.202,.484,.695]) for x in (.010,.505)]
    for ax in [a,c]:us(ax);scale(ax)
    title(a,'(a) Observed He concentration')
    title(c,'(b) Wells per 100-km block')
    cmap=mpl.colormaps['viridis'];norm=LogNorm(.01,d.obs.max())
    w=d.sample(frac=1,random_state=42)
    a.scatter(w.x,w.y,s=2.1,c=w.obs,cmap=cmap,norm=norm,edgecolors='none',alpha=.76,zorder=3,rasterized=True)
    bar(f,[.067,.152,.372,.038],cmap,norm,[.01,.03,.1,.3,1,3,10],'Observed He (mol%)')
    pal=['#c6dcec','#83b8d7','#397da8','#173e68']
    ix=lambda v:int(np.searchsorted([10,50,100],v,side='right'))
    field(c,b,lambda r:pal[ix(r.n)])
    labels=['1–9','10–49','50–99','≥100']
    legend(f,[Patch(facecolor=h,label=l) for h,l in zip(pal,labels)],.136,.748,space=1.0,size=9.0)
    output(f,1)
def fig2():
    f=plt.figure(figsize=(W,3.58))
    a,c=[f.add_axes([x,.307,.484,.596]) for x in (.010,.505)]
    z=np.load(V/'outlines.npz')
    us(a,shade='#fbfbfa',line='#adb4b8',lw=.25)
    title(a,'(a) Geological regions of sampled wells')
    a.add_collection(LineCollection([z[k] for k in z.files if k.startswith('basin')],color='#59656a',lw=.41,zorder=2))
    for j in range(6):
        t=d[d.G6==j+1].drop_duplicates(['x','y'])
        a.scatter(t.x,t.y,s=3.3,c=rcols[j],lw=0,zorder=4,rasterized=True)
    scale(a)
    title(c,'(b) Depth to basement')
    dep=np.load(V/'depth.npz')
    us(c,shade='#d5d9db',line='#5c5c5c',lw=.24)
    cmap=mpl.colormaps['magma_r'].copy()
    norm=Normalize(0,14)
    c.imshow(np.ma.masked_invalid(dep['depth']),origin='lower',extent=dep['extent'],
        interpolation='nearest',cmap=cmap,norm=norm,zorder=0)
    c.add_collection(LineCollection([z[k] for k in z.files if k.startswith('domain')],color='#162e39',
        lw=.47,ls=(0,(4,2)),zorder=2.5))
    scale(c)
    for k in range(6):
        x=[.028,.304][k//3]
        y=.265-(k%3)*.053
        f.add_artist(Line2D([x],[y],ls='',marker='o',color=rcols[k],ms=5.65,transform=f.transFigure))
        f.text(x+.014,y,f'G{k+1}  '+regions[k],va='center',fontsize=8.9)
    legend(f,[Line2D([],[],color='#59656a',lw=.85,label='Basin boundary')],.032,.25,size=8.9)
    bar(f,[.551,.264,.398,.031],cmap,norm,[0,2,4,6,8,10,12,14],'Depth below land surface (km)',extend='max')
    legend(f,[Line2D([],[],color='#162e39',lw=.85,ls='--',label='Basement domain')],.032,.749,size=8.9)
    output(f,2)
TRAIN='#A5A5A5'; HELD='#693B86'
def fig3():
    from matplotlib.patches import FancyArrowPatch
    extra=2.28
    H=5.58+extra-.44
    f=plt.figure(figsize=(W,H))
    def panel(x,y,w,h,shift=.306,trim=0.):
        return f.add_axes([x,(5.58*y+extra-shift)/H,w,(5.58*h-trim)/H])
    a=panel(.019,.559,.50,.37);us(a);scale(a)
    title(a,'(a) First spatial holdout')
    field(a,b,lambda t:HELD if t.test1 else TRAIN)
    legend(f,[Patch(fc=TRAIN,label='Training (213)'),Patch(fc=HELD,label='Held out (54)')],(.518*5.58+extra-.306)/H,.269,size=9.1)
    c=panel(.617,.597,.357,.332)
    title(c,'(b) Nearest training well','y')
    distances=read('dist1').km
    vals,bins=np.histogram(distances,np.arange(0,131,10))
    assert vals.sum()==len(distances)==2080
    c.bar(bins[:-1],vals,width=9.7,align='edge',color=HELD)
    import matplotlib.patheffects as pe
    c.axvline(distances.median(),color=RED,ls='--',lw=1.1,
              path_effects=[pe.withStroke(linewidth=2.1, foreground='white')])
    c.text(.968,.95,f'n = {len(distances):,} wells\nMedian = {distances.median():.1f} km',transform=c.transAxes,
           ha='right',va='top',fontsize=9.0)
    c.set(xlim=(0,120),xticks=[0,20,40,60,80,100,120])
    c.set_xlabel('Distance (km)');c.set_ylabel('Held-out wells')
    f.text(.024,(.466*5.58+extra-.145)/H,'(c) Matched prediction and evaluation',size=10.6)
    m=panel(.024,.014,.952,.423,shift=0.,trim=.080)
    m.axis('off');m.set_xlim(0,1);m.set_ylim(0,1)
    def txt(x,y,s,size=9.0,bold=False,color=INK):
        m.text(x,y,s,ha='center',va='center',size=size,color=color,weight='bold' if bold else 'normal',linespacing=1.2)
    def box(x,y,w,h,head,line,color=DARK):
        m.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=color,lw=.66))
        m.add_patch(Rectangle((x,y+h-.026),w,.026,facecolor=color,lw=0))
        txt(x+w/2,y+h*.677,head,9.4,True,color)
        txt(x+w/2,y+h*.29,line,8.7)
    def arrow(x,y,u,v):
        m.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',lw=.82,shrinkA=.15,shrinkB=.6,mutation_scale=8,color='#52636e'))
    box(.002,.661,.254,.315,'National well dataset','9,337 well medians\n21 mapped predictors')
    box(.33,.661,.326,.315,'50 spatial holdouts','267 blocks of 100 × 100 km\nNo shared well identifiers')
    box(.732,.661,.266,.315,'Nearest training well','Distance by well\nand holdout')
    arrow(.257,.814,.33,.814);arrow(.657,.814,.732,.814)
    box(.002,.32,.303,.242,'Random forest','600 trees per split',BLUE)
    box(.33,.32,.326,.242,'TabICLv2','Fixed weights, 8 estimators',ORANGE)
    box(.732,.32,.266,.242,'Error by distance','98,664 pairs per model',TEAL)
    arrow(.864,.66,.864,.564)
    rf_center, tab_center = .1535, .493
    m.plot([tab_center,tab_center],[.661,.614],color='#52636e',lw=.82)
    m.plot([rf_center,tab_center],[.614,.614],color='#52636e',lw=.82)
    for center in (rf_center, tab_center):
        arrow(center,.615,center,.562)
    box(.002,.009,.654,.213,'Mean '+BOLD_LOG10+' prediction per well','At least 5 holdouts: 9,115 wells in 263 blocks',TEAL)
    m.plot([rf_center,rf_center,.691,.691],[.319,.273,.273,.439],color='#52636e',lw=.75)
    m.plot([tab_center,tab_center],[.319,.273],color='#52636e',lw=.75)
    arrow(.691,.439,.732,.439);arrow(.329,.273,.329,.223)
    box(.732,.009,.266,.213,'Equal weights','By well or by block',TEAL)
    arrow(.657,.115,.732,.115)

    # Independent branches use fixed per-model predictions, not successively trained estimators.
    f.text(.024,(extra-.162)/H,'(d) Well selection without model refitting',size=10.6)
    m=f.add_axes([.024,.045/H,.952,(extra-.30)/H])
    m.axis('off');m.set(xlim=(0,1),ylim=(0,1))
    box(.002,.775,.996,.221,'Same predictions for all three strategies (9,115 wells per model)',
        'Regional quotas are proportional to the number of evaluated wells in each region.',TEAL)
    specs=[
        (.002,.287,'National ranking','Select the top 912 wells\nnationwide.'),
        (.309,.382,'Hybrid allocation','Select 456 by regional quota, then the\ntop 456 remaining wells nationwide.'),
        (.711,.287,'Regional allocation','Select all 912 by quota,\nranking wells within regions.')]
    for x,w,head,label in specs:
        box(x,.350,w,.30,head,label,DARK)
    centers=[x+w/2 for x,w,_,_ in specs]
    for mid in [.722,.283]:
        m.plot([centers[0],centers[-1]],[mid,mid],lw=.78,c='#52636e')
    m.plot([.5,.5],[.775,.722],lw=.78,c='#52636e')
    for u in centers:
        arrow(u,.724,u,.650)
        m.plot([u,u],[.35,.283],lw=.78,c='#52636e')
    arrow(.50,.284,.50,.215)
    box(.002,.003,.996,.212,'Compare 912 selected wells per strategy',
        'High-He wells identified, precision and number of 50 × 50 km cells with at least one hit',TEAL)
    output(f,3)

def fig4():
    f=plt.figure(figsize=(W,5.95))
    st=read('Table_4')
    for j,m in enumerate(models):
        a=f.add_axes([.093+.494*j,.537,.398,.413])
        title(a,'('+('ab'[j])+') '+('Random forest' if not j else 'TabICLv2'),'both')
        a.set_xscale('log');a.set_yscale('log')
        a.set_xlim(.008,14);a.set_ylim(.008,14)
        a.plot([.008,14],[.008,14],ls=(0,(4,2)),color=RED,lw=.86,zorder=4)
        a.scatter(g.obs,10**g[m],s=3,color=cols[j],alpha=.31,edgecolor='none',rasterized=True,zorder=2)
        for axy in (a.xaxis,a.yaxis):
            axy.set_major_locator(mpl.ticker.FixedLocator([.01,.03,.1,.3,1,3,10]))
            axy.set_major_formatter(FuncFormatter(simple))
            axy.set_minor_locator(NullLocator())
        a.set_xlabel('Observed He (mol%)')
        a.set_ylabel('Predicted He (mol%)')
        t=st[(st.region=='Total')&(st.model==m)].iloc[0]
        a.text(.031,.963,f'n = {len(g):,}\n{R2} = {t.sample_r2:.4f}\nMAE = {t.sample_mae:.5f} mol%',transform=a.transAxes,
            va='top',ha='left',fontsize=8.8,linespacing=1.14,bbox=dict(facecolor='white',ec='#8c8c8c',lw=.45,pad=2.4))
    a=f.add_axes([.026,.111,.533,.302])
    title(a,'(c) Block-level MAE reduction')
    us(a,line='#949a9c',lw=.28)
    scale(a)
    pal=['#9e3523','#e26942','#f8a56c','#fcdabb','#b9e0d7','#65bbad','#228c80','#005c56']
    brk=[-.05,-.01,-.002,0,.002,.01,.05]
    field(a,b[b.eligible],lambda r:pal[np.searchsorted(brk,r.gain)])
    field(a,b[~b.eligible],lambda r:'white',edge='#6a747b',hatch='////',lw=.35)
    cb=f.add_axes([.042,.089,.50,.018])
    cb.imshow([np.arange(8)],cmap=ListedColormap(pal),extent=(0,8,0,1),aspect='auto',interpolation='nearest')
    cb.set_yticks([]);cb.set_xticks(range(1,8),[simple(n) for n in brk],fontsize=8)
    cb.set_xlabel('RF MAE − TabICLv2 MAE (mol%)',fontsize=9.2,labelpad=2)
    r=f.add_axes([.638,.119,.334,.278])
    title(r,'(d) Holdouts favoring TabICLv2','y')
    q=read('holdout_stats')
    q=q[q.area=='US']
    for j,k in enumerate(['sample','block']):
        sub=q[q.weighting==k].set_index('metric').loc[['r2','mae_mol_pct']]
        assert sub.n_valid.eq(50).all()
        bars=r.bar(np.arange(2)+(j-.5)*.34,sub.wins,.32,color=cols[j])
        r.bar_label(bars,padding=2,fontsize=9.2,fmt='%d')
    r.set(ylim=(0,54),yticks=[0,10,20,30,40,50])
    r.set_xticks([0,1],['Higher '+R2,'Lower MAE'])
    r.set_ylabel('Number of holdouts')
    legend(f,[Patch(fc=h,label=l) for h,l in zip(cols,['Well-weighted','Block-weighted'])],.016,.81,size=8.45,space=1.0)
    output(f,4)
def fig7():
    f=plt.figure(figsize=(W,4.93))
    a,c,r,s=[f.add_axes([x,y,.39,.329]) for y in [.596,.096] for x in [.097,.585]]
    t=read('Table_4').query("region=='Total'").set_index('model')
    title(a,'(a) He threshold of 0.30 mol%','y')
    title(c,'(b) Top 10% of predicted concentrations','y')
    for j,m in enumerate(models):
        bars=a.bar(np.arange(3)+(j-.5)*.349,t.loc[m,['TP','FP','FN']].astype(int),.33,color=cols[j])
        a.bar_label(bars,padding=1.5,fontsize=8.6,fmt=lambda z:f'{z:,.0f}')
    a.set_xticks(range(3),['True\npositive','False\npositive','False\nnegative'])
    a.set_ylabel('Number of wells')
    a.set_ylim(0,2700)
    a.set_yticks([0,500,1000,1500,2000,2500])
    a.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
    z=read('top_hits')
    for j,row in enumerate(z.itertuples()):
        col=cols[j]
        c.bar(j,row.high,.59,color=col)
        c.bar(j,row.chosen-row.high,.59,bottom=row.high,edgecolor='#666666',lw=.38,hatch='////',color='#fafafa')
        c.text(j,row.high*.54,f'{row.high} hits\n({row.high/row.chosen:.1%})',ha='center',va='center',color='white',size=9.2)
        c.text(j,950,f'{row.chosen-row.high} false positives',va='bottom',ha='center',size=8.45)
    c.set_xlim(-.52,1.52);c.set_ylim(0,1070);c.set_yticks([0,250,500,750,1000])
    c.set_xticks([0,1],['RF\n(29 blocks)','TabICLv2\n(32 blocks)'])
    c.set_ylabel('Selected wells')
    title(r,'(c) Redistribution of selected wells','x')
    sel=read('top_blocks')
    sel['change']=sel.TabICLv2_chosen-sel.RF_chosen
    top=sel.loc[sel.change.abs().nlargest(6).index].sort_values('change')
    y=np.arange(len(top))
    bars=r.barh(y,top.change,.61,color=[TEAL if v>0 else '#c75b46' for v in top.change])
    r.set_yticks(y,[name.replace('_',', ').replace('-','−') for name in top[B]],fontsize=8.6)
    r.axvline(0,color='#333333',lw=.6)
    r.set(xlim=(-188,105),xticks=[-150,-100,-50,0,50,100])
    r.set_xlabel('Change in count per block')
    r.bar_label(bars,padding=2.2,fontsize=8.5,fmt=lambda u:f'{u:+.0f}'.replace('-','−'))
    title(s,'(d) Top 10% within each holdout','y')
    z=read('top_splits').sort_values('diff')
    s.bar(np.arange(1,51),z['diff'],width=.9,color=[TEAL if v>0 else '#c75b46' for v in z['diff']])
    s.set(xlim=(0,51),ylim=(-36,45),xticks=[1,10,20,30,40,50],yticks=[-30,-15,0,15,30,45])
    s.set_xlabel('Holdout rank by change in hits')
    s.set_ylabel('Change in high-He hits')
    s.axhline(0,color='#444444',lw=.62)
    s.text(.04,.93,'27 gains, 6 ties, 17 losses',transform=s.transAxes,va='top',fontsize=8.8)
    style=dict(frameon=True,framealpha=1,edgecolor='none',facecolor='white',fontsize=8.9,handlelength=1.05,handletextpad=.42,borderpad=.23,labelspacing=.20,borderaxespad=.26)
    a.legend(handles=[Patch(fc=h,label=l) for h,l in zip(cols,models)],loc='upper right',**style)
    def changes():
        return [Patch(fc=TEAL,label='Increase'),Patch(fc='#c75b46',label='Decrease')]
    r.legend(handles=changes(),loc='upper left',**style)
    s.legend(handles=changes(),loc='upper left',bbox_to_anchor=(.018,.83),**style)
    output(f,7)

def fig8():
    f=plt.figure(figsize=(W,5.55))
    a,c,r,s=[f.add_axes([x,y,.395,.318]) for y in [.616,.153] for x in [.098,.586]]
    summary=[]
    for region,ax,pref in [(1,a,'(a) Western and central Rockies (G1)'),(4,c,'(b) East (G4)')]:
        title(ax,pref,'x')
        t=g[g.G6.eq(region)].copy()
        t['bin']=np.searchsorted(np.array([.05,.1,.3,1]),np.round(t.obs,8),side='right')
        xx=np.arange(5)
        for j,m in enumerate(models):
            er=t[m]-np.log10(t.obs)
            means=er.groupby(t.bin).mean().reindex(xx)
            ax.barh(xx+(j-.5)*.345,means,height=.32,color=cols[j])
            for i,v in enumerate(means):
                summary.append(dict(region=region,bin=i,model=m,n=int((t.bin==i).sum()),mean_signed_log_error=v))
        ax.set_yticks(xx,['<0.05','0.05–0.1','0.1–0.3','0.3–1','≥1'],fontsize=8.65)
        ax.set_ylim(4.58,-.58)
        ax.axvline(0,color=INK,lw=.68)
        ax.set_xlabel('Mean signed '+LOG10+' error')
        ax.set_ylabel('Observed He (mol%)',fontsize=9.1,labelpad=1.3)
        ax.set_xlim(-1.65,.55);ax.set_xticks([-1.2,-.8,-.4,0,.4])
    out(summary,'case_errors')
    for ax,ix,label in [(r,g.berea,'(c) Michigan Basin: Berea (n = 12)'),(s,g.az,'(d) Arizona block (n = 15)')]:
        title(ax,label,'y')
        t=g[ix].sort_values('obs')
        x=np.arange(1,len(t)+1)
        ax.set_yscale('log')
        if ax is s:
            for xx in x[t.pinta]:
                ax.axvspan(xx-.5,xx+.5,color='#e4eeec',lw=0,zorder=-2)
        ax.plot(x,t.obs,ls='',color=INK,marker='o',ms=3.9,zorder=5)
        ax.axhline(.3,ls=(0,(3,2)),lw=.82,color=RED)
        for j,m in enumerate(models):
            ax.scatter(x+(j-.5)*(.60 if ax is r else .42),10**t[m],s=15,c=cols[j],marker=['s','D'][j],
                       edgecolors='white',linewidths=.4,zorder=6)
        ax.set_xlim(.10,len(t)+.90)
        ax.set_xticks([1,3,6,9,12] if ax is r else [1,4,8,12,15])
        ax.set_xlabel('Well rank by observed He')
        ax.set_ylabel('He concentration (mol%)')
        ax.set_ylim(*((.046,1.04) if ax is r else (.098,14)))
        ax.set_yticks([.05,.1,.2,.3,.5,1] if ax is r else [.1,.3,1,3,10])
        ax.yaxis.set_major_formatter(FuncFormatter(simple))
        ax.yaxis.set_minor_locator(NullLocator())
    legend(f,[key('Observed',INK),key('RF',BLUE,'s'),key('TabICLv2',ORANGE,'D'),
           Line2D([],[],ls='--',color=RED,label='0.30 mol%',lw=.85),
           Patch(fc='#e4eeec',ec='#bacdc9',lw=.5,label='Pinta Dome')],.01,size=9.1,space=1.15)
    output(f,8)

if __name__=='__main__':
    for plot in [fig1,fig2,fig3,fig4,fig7,fig8]:
        plot()
    import density_figures
    density_figures.fig5()
    density_figures.fig6()
