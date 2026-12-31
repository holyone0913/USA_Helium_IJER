"""Draw the coverage figures at a 50 km reporting resolution, not a new fit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import evaluate as ev
from evaluate import ROOT,O
ev.O=O
V=ROOT/'data/maps'
W=A=S=O
models=['RF','TabICLv2']
pol=['National','Hybrid','Regional']
D=W/'figures'
D.mkdir(exist_ok=True)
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
GREY='#656565';INK='#191919';RED='#b43636';WIDTH=178/25.4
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

def panel_title(a,txt,axis=None):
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

def legend(f,keys,y=.004,x=.5,cols=None,size=9.4,space=1.5):
    return f.legend(handles=keys,ncol=cols or len(keys),loc='lower center',bbox_to_anchor=(x,y),
        handlelength=1.25,borderaxespad=0,handletextpad=.4,columnspacing=space,fontsize=size)
def key(name,col,m='o',s=5):
    return Line2D([],[],color=col,label=name,marker=m,ls='',ms=s,mew=.35,mec='white')
def pp(code):
    z=np.load(V/'borders.npz')
    return [z[k] for k in z.files if k.startswith(code)]
states=pp('state');shore=pp('shore')

import matplotlib.patheffects as pe

p=pd.read_csv(A/'well_selections.csv',dtype={'api10':str},float_precision='round_trip')
r0=pd.read_csv(S/'regions.csv').query("model=='TabICLv2' and grid_km==50")
r=pd.DataFrame([dict(region=int(q.region[1:]),policy=k,hits=q[k+'_hits'],selected=q[k+'_selected'],hit_blocks=q[k]) for _,q in r0.iterrows() for k in pol]).set_index(['region','policy'])
v0=pd.read_csv(S/'pooled.csv').query("grid_km==50")
v=pd.DataFrame([dict(model=q.model,policy=k,hits=q[k+'_hits'],hit_blocks=q[k]) for _,q in v0.iterrows() for k in pol]).set_index(['model','policy'])
assert p.api10.nunique()==len(p)==9337
ij=np.floor(p[['x_epsg5070_m','y_epsg5070_m']].values/50000).astype(int)
p['cell_id']=[f'{x}_{y}' for x,y in ij]
d=pd.read_csv(S/'cell_counts.csv').query("model=='TabICLv2' and grid_km==50").sort_values('cell_id')
for model in models:
    for k in pol:
        h=p[p[model+'_'+k] & p.high]
        assert len(h)==v.loc[(model,k),'hits']
        assert h.cell_id.nunique()==v.loc[(model,k),'hit_blocks']
        if model=='TabICLv2':
            assert np.array_equal(h.groupby('cell_id').size().reindex(d.cell_id,fill_value=0).to_numpy(),d[k])
            for reg in range(1,7):
                assert h[h.G6==reg].cell_id.nunique()==r.loc[(reg,k),'hit_blocks']
def export(f,s):
    f.canvas.draw()
    bb=f.get_tightbbox(f.canvas.get_renderer())
    margins=np.array([bb.x0,bb.y0,f.get_figwidth()-bb.x1,f.get_figheight()-bb.y1])*25.4
    print(s,'mm margins',margins.round(2))
    f.savefig(D/f'Fig{s}_preview.png',dpi=165)
    if '--draft' in sys.argv:
        plt.close(f)
        return
    f.savefig(D/f'Figure_{s}.png',dpi=400)
    f.savefig(D/f'Figure_{s}.pdf',dpi=500)
    f.savefig(D/f'Figure_{s}.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
def clean(ax):
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True);sp.set_linewidth(.4);sp.set_color('#82919a')
def national():
    f=plt.figure(figsize=(WIDTH,6.20))
    t=d.copy()
    t[['grid_x','grid_y']]=t.cell_id.str.split('_',expand=True).astype(int)
    t['classid']=np.select([(t.National>0)&(t.Hybrid>0),t.Hybrid>0,t.National>0,t.high>0],[0,1,2,3],default=4)
    assert list(t.classid.value_counts().sort_index())==[50,21,6,118,485]
    colors=['#264E77','#15947E','#D4652E','#A2ACB6','#DEE5EA']
    a=f.add_axes([.009,.464,.689,.484])
    us(a,'#f7f8f9','#8e989e',.31)
    a.set(xlim=(-2400,2300),ylim=(245,3225))
    for row in t.itertuples():
        x,y=50*row.grid_x,50*row.grid_y
        a.add_patch(Rectangle((x,y),50,50,color=None,fc=colors[row.classid],edgecolor='white',lw=.14,zorder=3))
        if row.classid==3:a.plot(x+25,y+25,'o',color='white',mew=0,ms=1.36,zorder=4)
    for label,point,loc in [('G1',(-1025,1925),(-1870,2100)),('G2',(-225,1775),(225,2440)),('G3',(-275,925),(200,450)),('G4',(1125,1925),(2010,1480)),('G5',(-825,1175),(-1530,890)),('G6',(-1125,2975),(-1620,3070))]:
        a.annotate(label,xy=point,xytext=loc,ha='center',va='center',color=INK,fontsize=9.2,zorder=8,
             path_effects=[pe.withStroke(linewidth=1.6,foreground='white')],
             arrowprops={'arrowstyle':'-','color':INK,'lw':.56,'shrinkA':1,'shrinkB':.5})
    scale(a,-2240,500)
    f.text(.012,.966,'(a) TabICLv2: coverage by 50-km cell',size=10.6)
    f.text(.720,.864,'(b) High-He hits by region',size=10.6)
    tb=f.add_axes([.718,.514,.272,.332]);tb.set(xlim=(0,1),ylim=(-.1,7.9));tb.axis('off')
    for j,x in enumerate([.070,.327,.640,.905]):
        tb.text(x,7.33,['','National','Hybrid','Δ'][j],ha='center',va='center',fontsize=9.2)
    for y in [7.85,6.8,.12]:tb.axhline(y,c='#555',lw=.54)
    for i in range(6):
        first=r.loc[(i+1,'National'),'hits'];second=r.loc[(i+1,'Hybrid'),'hits']
        y=6.21-i*1.1
        for j,(x,s) in enumerate(zip([.070,.327,.640,.905],[f'G{i+1}',str(first),str(second),f'{second-first:+d}'.replace('-','−')])):
            tb.text(x,y,s,fontsize=9.3,va='center',ha='center',color=(TEAL if second>first else ORANGE) if j==3 else INK)
    # Both legend rows belong to the map. Match each row to its visible footprint.
    def map_key(x,y,idx,label):
        f.add_artist(Rectangle((x-.008,y-.009),.016,.018,facecolor=colors[idx],lw=0,transform=f.transFigure))
        if idx==3:
            f.add_artist(Line2D([x],[y],transform=f.transFigure,marker='o',color='white',ms=2,mew=0,ls='none'))
        obj=f.text(x+.015,y,label,fontsize=9.5,va='center')
        return obj
    keys=[map_key(.071,.443,0,'Both (50)'),map_key(.242,.443,1,'Hybrid only (21)'),
          map_key(.486,.443,2,'National only (6)'),map_key(.071,.411,3,'High He, missed by both (118)'),
          map_key(.398,.411,4,'No observed high He (485)')]
    f.canvas.draw()
    assert all(k.get_window_extent().x1 < a.get_window_extent().x1 for k in keys)
    print('US map width (mm) before / after',round(5.70*.337*4800/3080*25.4,1),round(a.get_position().width*178,1))
    for j,(x,met,title,lab,ylim) in enumerate([(.095,'hits','(c) High-He wells identified','Number of wells',1000),(.595,'hit_blocks','(d) 50-km cells with a hit','Number of cells',90)]):
        ax=f.add_axes([x,.080,.383,.270]);panel_title(ax,title,'y')
        for k,model in enumerate(models):
            vals=[int(v.loc[(model,key),met]) for key in pol]
            bars=ax.bar(np.arange(3)+(k-.5)*.345,vals,width=.342,color=[BLUE,ORANGE][k],label=model)
            ax.bar_label(bars,padding=1.8,fontsize=8.9)
        ax.set_xticks([0,1,2],pol)
        ax.set(ylim=(0,ylim),xlim=(-.57,2.57),ylabel=lab)
        ax.tick_params(axis='x',length=0,pad=3.5)
    legend(f,[Patch(facecolor=c,label=n) for c,n in zip([BLUE,ORANGE],models)],y=.015,size=9.5)
    export(f,'10')
def regional():
    f=plt.figure(figsize=(10.4,4.75))
    names=['Western and central Rockies','Central Plains','South and Gulf Coast','East','Southwest','Northern Rockies']
    tags=[('Pinta Dome',(.155,.376)),('Hugoton',(.166,.566)),('Brookesmith',(.16,.34)),('Clayton',(.635,.91)),('Pecos Slope',(.156,.825)),('Riley Ridge',(.40,.349))]
    green='#128173';pink='#98527F';gray='#AAB6BF'
    for i in range(6):
        j=i+1;u=p[p.G6==j].copy()
        x=.008+(i%3)*.331
        y=.569-(i//3)*.466
        width=.322;height=.375
        ax=f.add_axes([x,y,width,height])
        us(ax,shade='#f7f8f9',line='#949ca1',lw=.36)
        ax.axis('on');clean(ax)
        ax.set_title(f'({chr(97+i)}) G{j}  {names[i]}',loc='left',pad=3,size=10.45)
        cx=(u.x.min()+u.x.max())/2;cy=(u.y.min()+u.y.max())/2
        asp=width*f.get_figwidth()/(height*f.get_figheight())
        w=max(np.ptp(u.x.to_numpy()),np.ptp(u.y.to_numpy())*asp)*1.125;h=w/asp
        ax.set(xlim=(cx-w/2,cx+w/2),ylim=(cy-h/2,cy+h/2))
        a1=u.TabICLv2_Hybrid
        for z,mask,co,sz,marker,edge,lw in [(3,~u.high & ~a1,gray,3.55,'o','none',0),(4,u.high & ~a1,'none',10,'o',pink,.68),(5,~u.high & a1,ORANGE,12.4,'^','white',.28),(6,u.high & a1,green,13.4,'o','white',.32)]:
            ax.scatter(u.x[mask],u.y[mask],color=co,s=sz,marker=marker,edgecolor=edge,linewidth=lw,zorder=z)
        calls=[tags[i]]
        if j==6:calls.append(('Ledger',(.303,.775)))
        for feature,loc in calls:
            g=u[u.pinta] if i==0 else u[u.field.str.upper()==feature.upper()]
            assert len(g)
            if feature=='Ledger':ax.scatter(g.x,g.y,color=green,s=22,edgecolors='white',linewidths=.43,zorder=8)
            ax.annotate(feature,(g.x.median(),g.y.median()),xytext=loc,textcoords='axes fraction',fontsize=8.8,color=INK,zorder=9,
                ha='center',va='center',path_effects=[pe.withStroke(linewidth=2.2,foreground='white')],
                arrowprops={'arrowstyle':'-','lw':.55,'color':INK,'shrinkB':2,'shrinkA':1})
        L=200 if w>=1250 else 100
        xx=cx-.459*w;yy=cy-.435*h
        ax.plot([xx,xx+L],[yy,yy],lw=.78,marker='|',mew=.75,ms=3.5,c=INK,zorder=9,path_effects=[pe.withStroke(linewidth=2.2,foreground='white')])
        ax.text(xx+L*.5,yy+.022*h,f'{L} km',fontsize=8.2,color=INK,ha='center',va='bottom',zorder=10,path_effects=[pe.withStroke(linewidth=2,foreground='white')])
        a=r.loc[(j,'National')];s=r.loc[(j,'Hybrid')]
        f.text(x+width/2,y-.034,f'Hits: {s.hits} of {s.selected} selected     50-km cells: {a.hit_blocks} to {s.hit_blocks}',ha='center',size=9.2)
    keys=[Line2D([],[],ls='none',marker='o',color=green,ms=5.35,label='Selected, high He'),
          Line2D([],[],ls='none',marker='o',color=pink,mfc='white',ms=5.35,label='Not selected, high He'),
          Line2D([],[],ls='none',marker='^',color=ORANGE,ms=5.35,label='Selected, low He'),
          Line2D([],[],ls='none',marker='o',color=gray,ms=3.5,label='Not selected, low He')]
    legend(f,keys,.008,size=9.6,space=1.5)
    export(f,'A1')
def sensitivity():
    from resolution import draw
    with mpl.rc_context():
        draw('TabICLv2',export)

if __name__=='__main__':
    national()
    regional()
    sensitivity()
