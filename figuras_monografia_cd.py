import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import studentized_range
NOMES={'mahalanobis':'Mahalanobis','autoencoder':'Autoencoder','pca':'PCA','cusum':'CUSUM','zscore':'Z-Score','grubbs':'Grubbs',
'regressao':'Regressão','arima':'ARIMA','iqr':'IQR','svm':'One-Class SVM','lof':'LOF','knn':'KNN','kmeans':'K-Means','cblof':'CBLOF',
'isolation_forest':'Isolation Forest','gmm':'GMM','kde':'KDE','histogram':'HBOS','media_movel':'Média móvel'}
r=pd.read_csv("results/etapa1_ucr/comparacao_estatistica/tabelas/ranks_medios_rigido.csv").sort_values('rank_medio')
P=pd.read_csv("results/etapa1_ucr/comparacao_estatistica/tabelas/nemenyi_rigido.csv",index_col=0)
k,N=19,100
cd=studentized_range.ppf(0.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*N))
m=list(r.metodo); v=list(r.rank_medio)
# cliques: maximal runs of consecutive methods with all pairwise p>0.05
cl=[]
for i in range(k):
    j=i
    while j+1<k and all(P.loc[m[a],m[j+1]]>0.05 for a in range(i,j+1)): j+=1
    if j>i and not any(a<=i and j<=b for a,b in cl): cl.append((i,j))
print('CD',cd, cl)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5})
fig,ax=plt.subplots(figsize=(7.8,3.9)); ax.set_xlim(-4.2,24.2); ax.set_ylim(0.05,1.06); ax.axis('off')
y0=0.9
ax.plot([1,19],[y0,y0],color='#2b2b29',lw=0.9)
for t in range(1,20):
    ax.plot([t,t],[y0,y0+0.02],color='#2b2b29',lw=0.8); ax.text(t,y0+0.035,str(t),ha='center',va='bottom',fontsize=7.5,color='#52514e')
# CD bar
ax.plot([1,1+cd],[0.99,0.99],color='#1c5cab',lw=1.5); ax.text(1+cd/2,1.0,f'CD = {cd:.2f}'.replace('.',','),ha='center',va='bottom',fontsize=7.5,color='#1c5cab')
half=(k+1)//2
step=0.85/ (half+1)
for i,(mm,vv) in enumerate(zip(m,v)):
    if i<half:
        yy=y0-0.17-(i)*0.072
        ax.plot([vv,vv,0.7],[y0,yy,yy],color='#8a8984',lw=0.7)
        ax.text(0.5,yy,f'{NOMES[mm]} ({vv:.2f})'.replace('.',','),ha='right',va='center',fontsize=8)
    else:
        jj=k-1-i; yy=y0-0.17-jj*0.072
        ax.plot([vv,vv,19.3],[y0,yy,yy],color='#8a8984',lw=0.7)
        ax.text(19.5,yy,f'({vv:.2f}) {NOMES[mm]}'.replace('.',','),ha='left',va='center',fontsize=8)
# clique bars
ends=[]
for a,b in cl:
    L=next((i for i,e in enumerate(ends) if e < v[a]-0.15), None)
    if L is None: ends.append(0); L=len(ends)-1
    ends[L]=v[b]+0.05
    yy=y0-0.04-L*0.03
    ax.plot([v[a]-0.05,v[b]+0.05],[yy,yy],color='#eb6834',lw=2.2,solid_capstyle='round')
fig.subplots_adjust(left=0.01,right=0.99,top=0.97,bottom=0.02)
fig.savefig('results/analises_extras/figuras/cd_ucr_rigido_v2.png',dpi=220)
