"""Paired comparisons for a common 23-point grid and 3 matched training runs.
Units: drug and seed. Percentage point differences. No independence assumed across CFGs.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="3"
import numpy as np,pandas as pd
from pathlib import Path
from itertools import product
names=['base','tpae','q0','q0q1']
metrics=['inc1','inc5','lat1','lat5']
tab=Path(__file__).resolve().parent/"data"
d=pd.read_csv(tab/"per_compound.csv.gz",keep_default_na=False)
d=d[d.condition=="real"]
grid=np.arange(1.,12.1,.5)
drugs=np.sort(d.drug.unique())
assert len(drugs)==93
x={}
for a in names:
 j=d[d.arm==a].set_index(['seed','drug','cfg'])
 y=j.reindex(pd.MultiIndex.from_product([range(3),drugs,grid]))[metrics].to_numpy()
 assert np.isfinite(y).all(),(a,len(j),np.isnan(y).sum())
 x[a]=y.reshape(3,93,23,4)
def holm(ps):
 ps=np.array(ps);o=ps.argsort();v=np.zeros_like(ps)
 v[o]=np.minimum(1,np.maximum.accumulate(ps[o]*(len(o)-np.arange(len(o)))))
 return v
rng=np.random.default_rng(20261215)
B=100000
sg=rng.choice(np.array([-1,1],dtype=np.int8),size=(B,len(drugs)))
seedflips=np.array(list(product([-1,1],repeat=3)))
# Same bootstrap drugs and seeds on both sides of every contrast.
bw=rng.multinomial(93,[1/93]*93,size=20000)/93.
sw=rng.multinomial(3,[1/3]*3,size=len(bw))/3.
def F(x):
 return {'CFG3':x[...,4,:],'Avg1-12':x.mean(-2),'Peak1-12':x.max(-2)}
def dif(x,y):
 a,b=F(x),F(y)
 return {k:a[k]-b[k] for k in a}
def flips(delta,mid,signs):
 tmp=((signs@delta.reshape(len(delta),-1))/len(delta)).reshape(-1,23,4)
 return dif(mid+.5*tmp,mid-.5*tmp)
def boot(y):
 return (bw@y.mean(0).reshape(93,-1)).reshape(-1,23,4)
def crossed(y):
 tmp=(bw@y.transpose(1,0,2,3).reshape(93,-1)).reshape(-1,3,23,4)
 return np.einsum('bi,bijk->bjk',sw,tmp)
all_rows=[]
for a,b in [('q0q1','base'),('q0q1','tpae'),('q0q1','q0'),('q0','base'),('q0','tpae')]:
 A=x[a];C=x[b]
 am=A.mean((0,1));cm=C.mean((0,1));mid=(am+cm)/2
 observed=dif(am,cm); byseed=dif(A.mean(1),C.mean(1))
 seednull=flips((A-C).mean(1),mid,seedflips)
 drug_ci=dif(boot(A),boot(C))
 cross_ci=dif(crossed(A),crossed(C))
 count={k:np.zeros(4,dtype=int) for k in observed}
 for start in range(0,B,2500):
  null=flips((A-C).mean(0),mid,sg[start:start+2500].astype('float64'))
  for k in count:count[k]+=(np.abs(null[k])>=np.abs(observed[k])-1e-10).sum(0)
 for k in observed:
  for i,metric in enumerate(metrics):
   y=observed[k][i]
   vals=byseed[k][:,i]
   lo,hi=np.quantile(drug_ci[k][:,i],[.025,.975])
   slo,shi=np.quantile(cross_ci[k][:,i],[.025,.975])
   all_rows.append(dict(protocol=k,method=a,baseline=b,metric=metric,method_pct=F(am)[k][i],baseline_pct=F(cm)[k][i],
        delta_pp=y,seed0=vals[0],seed1=vals[1],seed2=vals[2],positive_seeds=int((vals>0).sum()),drug_lo=lo,drug_hi=hi,cross_lo=slo,cross_hi=shi,
        p_drug=(count[k][i]+1)/(B+1),p_seed=(np.abs(seednull[k][:,i])>=abs(y)-1e-10).mean()))
r=pd.DataFrame(all_rows)
r['holm20']=r.groupby('protocol')['p_drug'].transform(holm)
r['holm60']=holm(r.p_drug)
keys = ['protocol','method','baseline','metric']
saved = pd.read_csv(tab/'stats.csv', keep_default_na=False).set_index(keys).sort_index()
recalc = r.set_index(keys).sort_index()
pd.testing.assert_index_equal(saved.index, recalc.index)
np.testing.assert_allclose(recalc[saved.columns], saved, rtol=0, atol=1e-7)
print('Verified all 60 contrasts against data/stats.csv.')
print(r[(r.metric=='inc5')&(r.method=='q0q1')].round(4).to_string(index=False))
print('Holm20',len(r[r.holm20<.05]),'Holm60',len(r[r.holm60<.05]))
