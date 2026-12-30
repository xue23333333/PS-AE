"""Check 300 evaluations, 100 summaries, intervals and 23-scale curves."""
from pathlib import Path
import hashlib
import random
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent/'data'
def read(file):
    return pd.read_csv(D/file,keep_default_na=False)
arms=['base','tpae','q0','q0q1']
grid=np.arange(1,12.01,.5)
runs=read('runs.csv')
stat=read('summary.csv').set_index(['arm','condition','cfg'])
paired=read('paired.csv')
delta=read('differences_vs_Q0.csv').set_index('cfg')
def eq(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def verify_ranks(pc):
    train=read('train_index.csv.gz')
    test=read('test_index.csv.gz')
    gallery=read('gallery.csv')
    queries=read('queries.csv')
    for frame,n in [(train,103781),(test,11520)]:
        assert len(frame)==n and np.array_equal(frame.write_idx,np.arange(n))
    assert set(test.k_bs13)==set(gallery.drug)
    assert len(gallery)==96 and test.groupby('k_bs13').size().eq(120).all()
    assert train.k_bs13.nunique()==865 and 'DMSO' in set(train.k_bs13)
    assert not set(train.k_bs13).intersection(test.k_bs13)
    ids=sorted((set(train.k_bs13)|set(test.k_bs13))-{'DMSO'})
    assert len(ids)==960 and set(random.Random(0).sample(ids,96))==set(test.k_bs13)
    assert train.verdict.eq('CORRECT_DRUG').sum()==98141
    assert train.k_bs13.eq('DMSO').sum()==120
    assert len(queries)==960 and queries.write_idx.is_unique
    assert queries.keep.sum()==923 and queries.keep.eq(queries.verdict.eq('CORRECT_DRUG')).all()
    indexed=test.set_index('write_idx').loc[queries.write_idx]
    for col in ('k_bs13','plate','well','verdict','gene_hash'):
        assert np.array_equal(indexed[col].to_numpy(),queries[col].to_numpy()),col
    active=queries.loc[queries.keep].set_index('write_idx').k_bs13
    compounds=np.unique(active)
    assert len(compounds)==93
    rng=np.random.default_rng(1512)
    while True:
        replacement=rng.permutation(compounds)
        if np.all(compounds!=replacement):
            break
    shuffle=read('shuffle.csv').set_index('query')
    assert np.array_equal(shuffle.loc[compounds].replacement,replacement)
    r=read('ranks.csv.gz')
    keys=['arm','seed','cfg','condition']
    assert len(r)==923*300 and r.groupby(keys).size().eq(923).all()
    assert not r.duplicated(keys+['row']).any()
    assert r.drug.eq(r.row.map(active)).all()
    for name in ('inc','lat'):
        rank=r[name+'_rank']
        assert rank.between(1,96).all()
        for k in (1,5):
            r[name+str(k)]=100.*(rank<=k)
    keys+=['drug']
    metrics=['inc1','inc5','lat1','lat5']
    agg=r.groupby(keys)[metrics].mean()
    agg['n_queries']=r.groupby(keys).size()
    expected=pc.set_index(keys).sort_index()
    pd.testing.assert_index_equal(agg.index,expected.index)
    eq(agg,expected[agg.columns])
    print('Verified split identifiers, expression permutation and all per-query rank aggregates.')

def check():
    for file,h in [
                   ('per_compound.csv.gz','94766232b5c33852710bf468557dcd67036204ba1aa53ae2b3f9d0b56a448e3d')]:
        assert hashlib.sha256((D/file).read_bytes()).hexdigest()==h
    if (D/'examples.npz').exists():
        assert hashlib.sha256((D/'examples.npz').read_bytes()).hexdigest()=='e5b9998868241b8858ce10a45f85fb26bb85818763cdf63696595a47c7292c8d'
        with np.load(D/'examples.npz',allow_pickle=False) as z:
            assert list(z['arms'])==arms and z['real'].shape==(4,3,128,128,5)
            assert z['generated'].shape==(4,3,4,128,128,5)
            assert all(np.isfinite(z[k]).all() for k in ('real','generated'))
            assert len({hashlib.sha256(u.tobytes()).digest() for k in ['real','generated']
                        for u in z[k].reshape(-1,128,128,5)})==60
            p=read('panel_a.csv').set_index(['drug','source','column'])
            assert len(p)==60 and p.index.is_unique
            for i,name in enumerate(z['names']):
                for j in range(3):
                    u=p.loc[(name,'measured',j+1)]
                    assert u.plate==z['test_plates'][i,j] and u.well==z['test_wells'][i,j]
                    assert u.row_id==z['indices'][i,j] and u.query_position==z['position'][i,j]
                    for k,a in enumerate(arms):
                        u=p.loc[(name,a,j+1)]
                        assert int(u.training_seed)==j and u.query_position==z['position'][i,0]
                        assert u.row_id==z['indices'][i,0] and u.cache_sha256==z['sha'][3*k+j]
        print('60 distinct crops, plate/well, seed and array metadata verified.')
    else:
        print('Panel a: image archive absent. Skipping pixel checks.')
    pc=read('per_compound.csv.gz')
    verify_ranks(pc)
    keys=['arm','seed','cfg','condition']
    met=['inc1','inc5','lat1','lat5']
    assert len(pc)==27900 and len(runs)==300 and len(stat)==100
    assert pc.drug.nunique()==93 and not pc.duplicated(keys+['drug']).any()
    assert not runs.duplicated(keys).any() and pc.groupby('drug').n_queries.nunique().eq(1).all()
    assert pc.groupby(keys).drug.nunique().eq(93).all() and pc.groupby(keys).n_queries.sum().eq(923).all()
    assert (pc.n_queries.min(),pc.n_queries.max())==(4,16)
    eq(pc.groupby(keys)[met].mean().sort_index(),runs.set_index(keys)[met].sort_index(),1e-8)
    keys2=['arm','condition','cfg']
    assert set(runs.seed)=={0,1,2}
    gr=runs.groupby(keys2)[met+['fid','kid']]
    assert gr.size().eq(3).all()
    agg=gr.mean().join(gr.std(ddof=1).add_suffix('_sd'))
    eq(agg,stat.loc[agg.index,agg.columns],1e-8)
    print('27,900 compound-level rows, all 300 hit rates per endpoint, 100 means and SDs verified.')
    # Advance through the original permutation draws before resampling compounds.
    rng=np.random.default_rng(20261215)
    rng.choice(np.array([-1,1],dtype=np.int8),size=(100000,93))
    weights=rng.multinomial(93,[1/93]*93,size=20000)/93
    assert len(paired)==6 and paired.method.eq('q0q1').all() and paired.protocol.eq('CFG3').all()
    fixed=pc.query("condition=='real' and cfg==3")
    for row in paired.itertuples():
        t=fixed.pivot(index=['seed','drug'],columns='arm',values=row.metric)
        gap=t.q0q1-t[row.baseline]
        eq(gap.groupby('seed').mean(),[row.seed0,row.seed1,row.seed2])
        eq(gap.mean(),row.delta_pp)
        eq(np.quantile(weights@gap.groupby('drug').mean().to_numpy(),[.025,.975]),
           [row.drug_lo,row.drug_hi])
    print('Six 95% paired compound intervals reproduced from 20,000 resamples.')
    t=pc.query("condition=='real'").pivot(index=['seed','cfg','drug'],columns='arm',values='inc5')
    change=(t.q0q1-t.q0).groupby(['cfg','seed']).mean().unstack('seed')
    assert list(delta.columns)==['seed_0','seed_1','seed_2'] and np.array_equal(delta.index,grid)
    eq(change,delta,1e-8)
    eq(read('panel_g_legend.csv').set_index('seed'),np.c_[change.loc[3],change.mean()],1e-8)
    print('All 69 paired differences verified. CFG 3',change.loc[3].round(4).to_list())
    print('Mean pp at CFG 3 and across the grid',change.loc[3].mean(),change.to_numpy().mean())
if __name__=='__main__':
    check()
