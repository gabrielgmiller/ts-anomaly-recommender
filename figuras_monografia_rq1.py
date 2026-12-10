import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
NOMES={'mahalanobis':'Mahalanobis','autoencoder':'Autoencoder','pca':'PCA','cusum':'CUSUM','zscore':'Z-Score','grubbs':'Grubbs',
'regressao':'Regressão','arima':'ARIMA','iqr':'IQR','svm':'One-Class SVM','lof':'LOF','knn':'KNN','kmeans':'K-Means','cblof':'CBLOF',
'isolation_forest':'Isolation Forest','gmm':'GMM','kde':'KDE','histogram':'HBOS','media_movel':'Média móvel'}
MED=[('acf1','ACF(1)'),('entropia_espectral','Entropia espectral'),('r2_tendencia_linear','$R^2$ de tendência'),('frac_atipicos_robustos','Fração de atípicos')]
t=pd.read_csv('results/analises_extras/rq1/rank_por_tercil.csv')
geral=t.groupby('metodo').rank_medio.mean().sort_values()
ordem=list(geral.index)
cols=[];labels=[]
for m,lab in MED:
    for f,fl in [('baixo','baixo'),('medio','médio'),('alto','alto')]:
        cols.append(t[(t.medida==m)&(t.faixa==f)].set_index('metodo').rank_medio.reindex(ordem).values); labels.append(fl)
M=np.array(cols).T
ramp=['#0d366b','#104281','#184f95','#1c5cab','#256abf','#2a78d6','#3987e5','#5598e7','#6da7ec','#86b6ef','#9ec5f4','#b7d3f6','#cde2fb']
cmap=LinearSegmentedColormap.from_list('b',ramp)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(7.6,6.4))
# gaps between measure blocks
X=[]; x=0
for i in range(len(cols)):
    X.append(x); x+=1+(0.35 if i%3==2 else 0)
for j,xx in enumerate(X):
    for i in range(len(ordem)):
        v=M[i,j]; c=cmap((v-3)/(14-3))
        ax.add_patch(plt.Rectangle((xx,i),0.96,0.94,color=c,lw=0))
        ax.text(xx+0.48,i+0.47,f"{v:.1f}".replace('.',','),ha='center',va='center',fontsize=7,color='white' if v<8.5 else '#2b2b29')
ax.set_xlim(-0.1,X[-1]+1.05); ax.set_ylim(len(ordem),-0.1)
ax.set_yticks(np.arange(len(ordem))+0.47); ax.set_yticklabels([NOMES[m] for m in ordem])
ax.set_xticks([xx+0.48 for xx in X]); ax.set_xticklabels(labels,fontsize=8,color='#52514e')
for k,(m,lab) in enumerate(MED):
    ax.text(X[3*k]+1.5,-0.7,lab,ha='center',va='bottom',fontsize=9,color='#2b2b29')
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel('Tercil da medida (um ponto por grupo base; 133 grupos informativos)',color='#52514e',fontsize=8)
fig.tight_layout(); fig.savefig('results/analises_extras/figuras/rq1_rank_por_tercil.png',dpi=220)
print(ordem)
