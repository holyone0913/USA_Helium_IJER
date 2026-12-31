import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'output'
(out/'figures').mkdir(exist_ok=True)
x=pd.read_csv(out/'allocation.csv')
x=x[x.split=='mean'].sort_values('share')
fig,axes=plt.subplots(1,3,figsize=(10,3.7),sharey=True)
for i,(ax,m) in enumerate(zip(axes,['TabICLv2','RF','CatBoost'])):
 t=x[x.model==m]
 ax.plot(t.recall,t.coverage,color='#394F67',lw=1.4)
 for j,(_,r) in enumerate(t.iterrows()):
  ax.scatter(r.recall,r.coverage,s=63,color=['#22578A','#598FC0','#00836C','#B87723','#A34032'][j],zorder=4)
  ax.annotate(str(r.share)+'%',(r.recall,r.coverage),xytext=(0,9 if j!=3 or i==0 else -17),textcoords='offset points',ha='center',fontsize=10)
 ax.set(title='('+chr(97+i)+')  '+m,xlim=(22,36.7),ylim=(25,42),xlabel='Well recall (%)',xticks=[24,27,30,33,36])
 ax.grid(axis='y',alpha=.25)
 ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Coverage of high-He cells (%)')
fig.tight_layout()
fig.savefig(out/'figures'/'Figure_11.png',dpi=400)


