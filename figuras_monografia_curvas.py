import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=pd.read_csv('results/recomendador/base_todas/por_serie.csv')
AB=[('recomendador_knn','Recomendador','#2a78d6'),('ranking_global','Ranking global','#eb6834'),('vencedor_frequente','Vencedor mais frequente','#eda100'),
    ('pool_estatico_faseC','Pool da Fase C','#1baf7a'),('classificador_hgb','Classificador HGB','#4a3aa7'),('aleatorio','Aleatório','#8a8984')]
ks=np.arange(1,20)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5})
fig,E=plt.subplots(2,2,figsize=(7.6,5.4),sharex=True)
for c,(rec,tit) in enumerate([('inf','Séries informativas (n = 241)'),('all','Todas as séries (n = 302)')]):
    sub=d[d.informativa] if rec=='inf' else d
    for ab,lab,cor in AB:
        s=sub[sub.abordagem==ab]; dest=ab=='recomendador_knn'
        kw=dict(color=cor,lw=2 if dest else 1.2,zorder=5 if dest else 2,marker='o' if dest else None,ms=3,label=lab)
        E[0,c].plot(ks,[s[f'regret@{k}'].mean() for k in ks],**kw)
        E[1,c].plot(ks,[100*s[f'acerto@{k}'].mean() for k in ks],**kw)
    E[0,c].set_title(tit,fontsize=9,color='#2b2b29')
    for r in (0,1):
        ax=E[r,c]; ax.axvline(6,color='#b5b4ad',ls=':',lw=1); ax.set_xticks([1,3,6,9,12,15,19]); ax.grid(axis='y',color='#ecebe7',lw=0.6)
        for sp in ('top','right'): ax.spines[sp].set_visible(False)
        ax.spines['left'].set_color('#b5b4ad'); ax.spines['bottom'].set_color('#b5b4ad'); ax.tick_params(colors='#52514e')
    E[0,c].set_ylim(0,110); E[1,c].set_ylim(0,102)
    E[1,c].set_xlabel('k = número de opções executadas',color='#52514e')
E[0,0].set_ylabel('regret@k médio (pontos)',color='#52514e'); E[1,0].set_ylabel('acerto@k (% das séries)',color='#52514e')
h,l=E[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,0.08,1,1))
fig.savefig('results/analises_extras/figuras/curvas_regret_acerto_v2.png',dpi=220)
