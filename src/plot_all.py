"""Run after reproduce.py. Each script has independent plotting defaults."""
from pathlib import Path
import runpy
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from evaluate import O
if __name__=='__main__':
    for script in ['panels','fig9','figures','fig_a3','fig_a4','fig_a5','fig_a6','plot']:
        with mpl.rc_context():
            runpy.run_path(str(Path(__file__).with_name(script+'.py')),run_name='__main__')
            plt.close('all')
    names=[str(n) for n in range(1,12)]+['A1','A2','A3','A4','A5','A6']
    for n in names:
        assert (O/'figures'/('Figure_'+n+'.png')).stat().st_size>5000,n
    print('Rebuilt figures 1-11 and A1-A6.')
