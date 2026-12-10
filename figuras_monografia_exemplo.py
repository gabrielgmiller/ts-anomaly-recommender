import pandas as pd, numpy as np, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,".")
from src.alarmes import pontos_para_alarmes
d=pd.read_csv("results/etapa1/deteccoes/realTraffic__speed_7578.csv.gz")
n=len(d); x=np.arange(n); y=d.value.values
lab=d.anomalia_real.values.astype(bool)
pts=d.anomalia_mahalanobis.values.astype(bool); al=pontos_para_alarmes(pts,0.01)
prob=min(int(0.15*n),750)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,(a,b)=plt.subplots(2,1,figsize=(7.6,3.6),sharex=True,gridspec_kw={'height_ratios':[3.2,1],'hspace':0.08})
for ax in (a,b):
    ax.axvspan(0,prob,color='#e5e4e0',lw=0)
    ed=np.flatnonzero(np.diff(np.r_[0,lab.astype(int),0]))
    for s,e in zip(ed[::2],ed[1::2]): ax.axvspan(s,e,color='#f6c9b2',lw=0)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#b5b4ad'); ax.spines['bottom'].set_color('#b5b4ad'); ax.tick_params(colors='#52514e')
a.plot(x,y,color='#2b2b29',lw=0.8)
a.set_ylabel('velocidade',color='#52514e')
b.vlines(x[pts],0.55,0.95,color='#9ec5f4',lw=0.8)
b.plot(x[al],np.full(al.sum(),0.25),'v',color='#1c5cab',ms=6)
b.set_ylim(0,1.05); b.set_yticks([0.75,0.25]); b.set_yticklabels(['decisões\npor ponto (182)','alarmes (11)'],fontsize=8)
b.set_xlabel('instante (observação)',color='#52514e')
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
fig.legend(handles=[Patch(color='#f6c9b2',label='janela rotulada'),Patch(color='#e5e4e0',label='segmento de ajuste (não pontuado)'),
 Line2D([],[],color='#9ec5f4',lw=1.5,label='ponto marcado'),Line2D([],[],marker='v',ls='',color='#1c5cab',label='alarme')],
 loc='upper center',ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(0.5,1.0))
fig.subplots_adjust(top=0.88,left=0.13,right=0.98,bottom=0.15)
fig.savefig('results/analises_extras/figuras/exemplo_alarmes_speed7578.png',dpi=220)
