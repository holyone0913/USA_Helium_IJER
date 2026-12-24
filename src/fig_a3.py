"""Figure A3: regional views of the two national models in Fig. 4."""
from pathlib import Path
import sys

from evaluate import O as DATA
OUT=DATA/'figures'
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.font_manager import findfont


TNR = 'Times New Roman'
if not any(f.name==TNR for f in mpl.font_manager.fontManager.ttflist): TNR='DejaVu Serif'
mpl.rcParams.update({
    'font.family':TNR, 'font.size':9, 'axes.edgecolor':'#464646',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.55,
    'axes.labelcolor':'#191919', 'text.color':'#191919',
    'xtick.major.width':.5, 'ytick.major.width':.5, 'xtick.major.size':2.2,
    'ytick.major.size':2.2, 'xtick.major.pad':2.3,'ytick.major.pad':2.3,
    'xtick.labelsize':8, 'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
    'mathtext.fontset':'custom','mathtext.rm':TNR, 'mathtext.it':TNR+':italic',
    'mathtext.bf':TNR+':bold','mathtext.default':'rm','mathtext.fallback':None,
    'grid.color':'#dedede', 'grid.linewidth':.4, 'axes.axisbelow':True
})
regions = ('Western and central Rockies','Central Plains','South and Gulf Coast',
           'East','Southwest','Northern Rockies')
models = {'RF':'#356C95', 'TabICLv2':'#CC642B'}
cut = .30
wells = pd.read_csv(DATA/'primary.csv',float_precision='round_trip',dtype={'api10':str})
ref = pd.read_csv(DATA/'Table_4.csv',float_precision='round_trip').set_index(['region','model'])
assert len(wells)==wells.api10.nunique()==9115 and wells.appearances.min()>=5
assert set(wells.G6.unique())==set(range(1,7)) and wells.eligible.all()
assert (wells.high==(wells.obs>=cut)).all()
np.testing.assert_allclose(np.log10(wells.obs),wells.log10_helium_mol_percent,atol=1e-14)
for m in models:
    np.testing.assert_allclose(10.**wells[m], wells[m+'_mol'],rtol=1e-12)

def evaluate(d, model):
    # One prediction per well: the mean OOB log prediction back-transformed to mol%.
    x, y = d.obs.to_numpy(), 10.**d[model].to_numpy()
    high, flag = x>=cut, y>=cut
    lx = np.log10(x)
    r2 = 1 - np.sum((lx-d[model].to_numpy())**2)/np.sum((lx-lx.mean())**2)
    return dict(n=len(x),high=high.sum(),TP=(flag&high).sum(),FP=(flag&~high).sum(),
                FN=(~flag&high).sum(),sample_r2=r2,sample_mae=np.mean(np.abs(x-y)),
                observed_max=x.max(),predicted_max=y.max(),pred_median_for_high=np.median(y[high]))

results = []
for i in range(7):
    d = wells if i==0 else wells[wells.G6==i]
    reg = 'Total' if i==0 else f'G{i}'
    for model in models:
        calc = evaluate(d,model)
        for stat in ['n','high','TP','FP','FN','sample_r2','sample_mae']:
            val = ref.loc[(reg,model),stat]
            np.testing.assert_allclose(calc[stat],val,atol=1.e-12,rtol=0)
        results.append(dict(region=reg,model=model,**calc))
scores = pd.DataFrame(results).set_index(['region','model'])
scores.to_csv(OUT/'Figure_A3_metrics.csv',encoding='utf-8-sig')
print('All 14 region/model and national rows match Table 4.',flush=True)

landscape = True
cols, rows = (3,2) if landscape else (2,3)
OUT.mkdir(parents=True,exist_ok=True)
W = 244
left,right,within,between = 13,2.4,3.5,11.6
top,bottom,vgap = (11.6,11.6,13.4) if landscape else (7.2,11.6,8.9)
width = height = (W-left-right-(cols-1)*between-cols*within)/(2*cols)
H = top+bottom+rows*height+(rows-1)*vgap
fig = plt.figure(figsize=(W/25.4,H/25.4),dpi=150)
print('Page width, height, panel side (mm):', W, H, width)
lo,hi = .008,14
ticks = [.01,.03,.1,.3,1,3,10]
assert wells[['obs','RF_mol','TabICLv2_mol']].min().min()>lo
assert wells[['obs','RF_mol','TabICLv2_mol']].max().max()<hi
stats_labels = []
for i,name in enumerate(regions,1):
    row,col = divmod(i-1,cols)
    x0 = left+col*(2*width+within+between)
    y0 = H-top-height-row*(height+vgap)
    sub = wells[wells.G6==i]
    heading = f'({chr(96+i)}) G{i}  {name} (n = {len(sub):,})'
    fig.text((x0+width+within/2)/W,(y0+height+(5.8 if landscape else 1.6))/H,heading,ha='center',va='bottom',size=9.65 if landscape else 10.1)
    for j,(m,color) in enumerate(models.items()):
        ax = fig.add_axes([(x0+j*(width+within))/W,y0/H,width/W,height/H])
        ax.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi))
        ax.set_aspect('equal', adjustable='box')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
        ax.tick_params(labelleft=j==0,labelbottom=row==rows-1,labelsize=7.6 if landscape else 8.4)
        ax.grid(True)
        for line in (ax.axvline,ax.axhline):
            line(cut,ls=(0,(1.2,1.7)),lw=.72,color='#525252',zorder=1.8)
        ax.scatter(sub.obs,10.**sub[m],s=2.55 if landscape else 3.4,alpha=.40,edgecolors='none',c=color,
                   rasterized=True,zorder=2)
        ax.plot([lo,hi],[lo,hi],ls=(0,(4,2)),color='#b43636',lw=.78,zorder=3)
        t = scores.loc[(f'G{i}',m)]
        # Keep the annotation above all predictions and clear of the 1:1 line.
        assert np.max(sub[m+'_mol']) < 10**(np.log10(lo)+.74*np.log10(hi/lo))
        ax.add_patch(mpl.patches.Rectangle((.019,.758 if landscape else .82),.626 if landscape else .672,.226 if landscape else .164,transform=ax.transAxes,
                     lw=.40,edgecolor='#939393',facecolor='white',zorder=4))
        if landscape:
            lab = ax.text(.50,1.028,m,ha='center',va='bottom',transform=ax.transAxes,
                          size=8.65,weight='bold',color=color,zorder=5)
        else:
            lab = ax.text(.166,.902,m,ha='center',va='center',transform=ax.transAxes,
                          size=8.55,weight='bold',color=color,zorder=5)
        desc = ax.text(.046 if landscape else .322,.862 if landscape else .894,
                       rf'$\mathrm{{R}}^{{\mathrm{{2}}}}$ = {t.sample_r2:.4f}'+f'\nMAE = {t.sample_mae:.5f}',
                       va='center',ha='left',transform=ax.transAxes,size=7.6 if landscape else 7.95,
                       linespacing=1.02,zorder=5)
        stats_labels.append((ax,lab,desc))
fig.text(.014,(bottom+rows*height/2+(rows-1)*vgap/2)/H,'Predicted He (mol%)',ha='center',va='center',rotation=90,size=10.2)
fig.text((W+left-right)/(2*W),.009,'Observed He (mol%)',ha='center',va='bottom',size=10.2)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
bb = fig.get_tightbbox(renderer)
margin = np.array([bb.x0*25.4,bb.y0*25.4,W-bb.x1*25.4,H-bb.y1*25.4])
print('Margins in mm:', margin.round(2))
for ax,lab,desc in stats_labels:
    np.testing.assert_allclose(ax.bbox.width, ax.bbox.height, atol=1e-8, rtol=0)
    delta = np.diff(ax.transData.transform(np.column_stack((ticks,ticks))), axis=0)
    np.testing.assert_allclose(delta[:,0],delta[:,1],atol=1e-8,rtol=0)
    assert not lab.get_window_extent(renderer).overlaps(desc.get_window_extent(renderer))
    assert ax.patches[0].get_window_extent(renderer).x1 > desc.get_window_extent(renderer).x1
    assert desc.get_window_extent(renderer).x1 < ax.get_window_extent(renderer).x1
assert len(stats_labels)==12
print('Equal log intervals in x and y, 45 degree reference line in all 12 panels')
fig.savefig(OUT/'Figure_A3_preview.png',dpi=155)
if '--draft' not in sys.argv:
    assert np.min(margin)>0
    fig.savefig(OUT/'Figure_A3.png',dpi=400)
    fig.savefig(OUT/'Figure_A3.pdf',dpi=600,metadata={'Title':'Figure A3. Regional helium predictions by two national models'})
    fig.savefig(OUT/'Figure_A3.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
