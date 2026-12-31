"""Standalone review plate. Bands and bars refer to observations, not prediction intervals."""
from figures import plt, mpl, ORANGE, BLUE, DARK, INK, legend, export, O, D, np, pd, Line2D, Patch, LOG10
import evaluate as ev
from evaluate import I,models as M
from matplotlib.ticker import NullLocator

w=pd.read_csv(O/"well_stability.csv")
s=pd.read_csv(O/"stability_summary.csv")
raw=ev.read("predictions/held_out.csv")
cols=[BLUE,ORANGE]
f=plt.figure(figsize=(8.3,5.65))
a,b,c,d=[f.add_axes([x,y,.404,.339]) for y in [.582,.114] for x in [.082,.58]]
for ax,head in zip([a,b,c,d],['(a) Variation across spatial holdouts','(b) Prediction errors by variability quartile',
                               '(c) Pinta Dome: 9 holdouts per well','(d) Riley Ridge: 10 holdouts per well']):
    ax.set_title(head,loc='left',fontsize=11,pad=5)
    ax.grid(axis='y')
ax=a
ax.set_xticks(np.arange(7),['US']+[f'G{i}' for i in range(1,7)])
ax.set(ylabel='Median within-well SD ('+LOG10+' scale)',ylim=(0,.104),xlim=(-.55,6.55))
ax.set_yticks(np.arange(0,.101,.02))
ax.axvline(.5,color='#aaa',lw=.65)
for i,(m,col) in enumerate(zip(M,cols)):
    q=s[s.model.eq(m)&s.scope.eq('q')].sort_values('group')
    h=s[s.model.eq(m)&s.scope.eq('G6')].sort_values('group')
    x=w[w.model.eq(m)]
    vals=[x.sd.median()]+list(h.median_sd)
    a.bar(np.arange(7)+(i-.5)*.35,vals,.338,color=col,label=m)
    bars=b.bar(np.arange(4)+(i-.5)*.39,q.factor2*100,.38,color=col)
    b.bar_label(bars,fmt='%.1f',fontsize=9,padding=1)
a.legend(loc='upper center',ncol=2,handlelength=1.25,columnspacing=1.45,borderpad=.1,borderaxespad=.25)
b.set_xticks(range(4),['Q1 (low)','Q2','Q3','Q4 (high)'])
b.set(ylim=(0,52),ylabel='Wells with a factor-of-two error (%)',xlim=(-.55,3.55))
b.set_yticks(range(0,51,10))
for ax,cl,nh in [(c,'pinta',9),(d,'riley',10)]:
    t=w[w[cl]&w.model.eq('RF')].sort_values(['mol',I])
    x=np.arange(1,len(t)+1)
    sub=raw[raw[I].isin(t[I])].groupby(I)
    assert t.appearances.eq(nh).all()
    ax.set(yscale='log',xlim=(.47,len(t)+.53),xlabel='Wells ordered by observed He',ylabel='He concentration (mol%)',ylim=(.008,15))
    ax.set_xticks(x)
    ax.set_yticks([.01,.03,.1,.3,1,3,10],['0.01','0.03','0.1','0.3','1','3','10'])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(.3,color='#575757',lw=.8,ls=(0,(4,3)))
    ax.scatter(x,t.mol,c=INK,s=17,marker='D',lw=0,zorder=5)
    for j,(m,col) in enumerate(zip(M,cols)):
        xp=x+(j-.5)*.31
        lower=10**sub[m].min().loc[t[I]]
        upper=10**sub[m].max().loc[t[I]]
        v=10**sub[m].mean().loc[t[I]]
        ax.vlines(xp,lower,upper,lw=1,color=col)
        ax.scatter(xp,v,s=18,fc=col,ec='white',lw=.3,zorder=4)
handles=[Line2D([],[],color=INK,ls='',marker='D',ms=4,label='Observed median')]
for m,col in zip(M,cols):
    handles.append(Line2D([],[],c=col,marker='o',lw=1,ms=4,label=m+' mean and range'))
handles.append(Line2D([],[],c='#575757',lw=1,ls='--',label='0.30 mol%'))
legend(f,handles,.006,size=9.5,space=1.4)
export(f,'A5')
