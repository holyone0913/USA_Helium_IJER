"""Exploratory center predictions, never scored as validation points."""
from evaluate import ROOT as ARC, O, A, read
import numpy as np
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm,ListedColormap,LinearSegmentedColormap,to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import NullLocator


mpl.rcParams.update({'font.family':'Times New Roman' if any(f.name=='Times New Roman' for f in mpl.font_manager.fontManager.ttflist) else 'DejaVu Serif','font.size':13,'pdf.fonttype':42,
                     'text.color':'#162633','axes.labelcolor':'#162633','axes.edgecolor':'#344556',
                     'xtick.color':'#162633','ytick.color':'#162633','axes.linewidth':.5})
NA='#b7bbc1'
REST='#f0f2f4'
INK='#172b3b'
PALETTE=['#197872','#c57a20','#7e4b8b','#477eb0','#bb5051','#67873a']
RAMP=[(.01,'#152762'),(.025,'#1856a1'),(.06,'#218bc1'),(.105,'#52b9c3'),(.18,'#a2dfce'),
      (.25,'#e2efc1'),(.30,'#ffe68b'),(.45,'#fda044'),(.8,'#eb5831'),(1.7,'#bf2635'),
      (4,'#840e39'),(10,'#490f31')]
CM=LinearSegmentedColormap.from_list('he', [((np.log10(v)+2)/3,c) for v,c in RAMP],1024)
NORM=LogNorm(.01,10,clip=True)
ticks=[.01,.03,.1,.30,1,3,10]
labels=['0.01','0.03','0.10','0.30','1','3','10']
effect=lambda w: [pe.withStroke(linewidth=w,foreground='white',alpha=.94)]

X,Y='x_epsg5070_m','y_epsg5070_m'
XY=[X,Y]
a=read('grid/estimates_5km.csv.gz')
EXT=np.array([-2360.,2260.,265.,3175.])
bounds=[EXT[0]-35,EXT[1]+35,EXT[2]-45,EXT[3]+30]
def full(t,v,fill):
    z=np.full((582,924),fill,dtype=float)
    z[t.row,t.col]=v
    return z
with np.load(ARC/'data/maps/census.npz') as states:
    borders=list(states.values())
all_us=full(a,1,0).astype(bool)
z=full(a,a.predicted_He_mol_pct,np.nan)
colored=CM(NORM(z))
colored[~np.isfinite(z)]=to_rgba(NA)
colored[~all_us]=0.
def show(ax,img):
    ax.imshow(img,extent=EXT,origin='upper',interpolation='nearest',zorder=1)
    ax.add_collection(LineCollection(borders,colors='white',linewidths=1.28,alpha=.70,zorder=2))
    ax.add_collection(LineCollection(borders,colors='#283d47',linewidths=.51,alpha=.77,zorder=3))
    l,h,b,t=bounds
    ax.set(xlim=(l,h),ylim=(b,t),aspect='equal',xticks=[],yticks=[])
    for sp in ax.spines.values(): sp.set_visible(False)

def scale(ax,small=True):
    l,h,b,t=bounds
    size=500
    start=l+.033*(h-l)
    y=b+.054*(t-b)
    lw=1.2
    d=(.011 if small else .009)*(t-b)
    line=ax.plot([start,start,start+size,start+size],[y+d,y,y,y+d],lw=lw,color=INK,zorder=6,solid_capstyle='butt')[0]
    line.set_path_effects(effect(2*lw))
    ax.text(start+.5*size,y+1.1*d,f'{size} km',ha='center',va='bottom',fontsize=8.2 if small else 11,
            path_effects=effect(2.2),zorder=6)


def he_bar(fig,box,fs=13):
    x,y,w,h=box
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=NORM,cmap=CM),cax=fig.add_axes(box),orientation='horizontal')
    cb.set_ticks(ticks,labels=labels)
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=3,labelsize=fs,pad=3)
    cb.ax.axvline(.3,color='#233441',lw=1)
    cb.ax.get_xticklabels()[3].set_weight('bold')
    cb.outline.set_linewidth(.5)
    cb.ax.set_title('Predicted He concentration (mol%, logarithmic scale)',pad=6,fontsize=fs+.7)
    fig.legend(handles=[Patch(facecolor=NA,label='No estimate')],frameon=False,fontsize=fs,
               bbox_to_anchor=(x+w+.035,y+.45*h),loc='center left',borderaxespad=0,handlelength=1.15,handletextpad=.45)


def appendix():
    fig=plt.figure(figsize=(8.6,12.7))
    fig.text(.5,.978,'(a) Predicted helium concentration',ha='center',va='center',fontsize=16)
    ax=fig.add_axes([.013,.548,.974,.418])
    show(ax,colored)
    scale(ax,small=True)
    he_bar(fig,[.114,.510,.614,.014],10.6)
    fig.text(.5,.457,'(b) Proximity to reference wells and predictor coverage',ha='center',va='center',fontsize=16)
    ax=fig.add_axes([.013,.029,.974,.418])
    vals=full(a,a.support_class,0).astype(int)
    colors=[NA,'#1c806d','#93cacc','#eebc61','#c65e36']
    img=ListedColormap(colors)(vals)
    img[~all_us]=0.
    show(ax,img)
    w=read(ARC/'data/samples.csv').groupby(A)[XY].mean()/1000
    ax.scatter(w[X],w[Y],s=.59,c='#112332',lw=.04,edgecolor='white',alpha=.75,zorder=5,rasterized=True)
    scale(ax,small=True)
    labs=['<100 km, known categories','100 km or farther, known categories',
          '<100 km, new category','100 km or farther, new category','No estimate']
    leg=[Patch(facecolor=colors[i],label=name) for i,name in zip([1,2,3,4,0],labs)]
    leg.append(Line2D([],[],ls='none',marker='o',color=INK,ms=4,label='Reference well'))
    fig.legend(handles=leg,loc='lower center',bbox_to_anchor=(.5,.005),borderaxespad=0,frameon=False,
               handlelength=1.05,handletextpad=.43,columnspacing=1.35,ncol=3,fontsize=10.3)

    out=O/'figures'
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/'Figure_A4.png',dpi=330)
    fig.savefig(out/'Figure_A4.pdf',dpi=400)
    plt.close(fig)
if __name__=='__main__': appendix()
