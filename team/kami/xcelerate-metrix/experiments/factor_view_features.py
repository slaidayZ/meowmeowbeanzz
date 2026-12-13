"""Multiple history-only factor views; target SKU removed when encoding outlet."""
import numpy as np
import pandas as pd


def build_factor_views(outlets, skus, shipments, pairs, end):
    end=pd.Timestamp(end);s=shipments.copy();s['date']=pd.to_datetime(s.date)
    if s.date.gt(end).any():raise ValueError('Future records')
    first=s[s.doc_type.eq('отгрузка')&s.units.gt(0)].groupby(['outlet_id','sku_id']).agg(first=('date','min'),n=('date','size'))
    h=s.groupby(['outlet_id','sku_id']).amount_kzt.sum().to_frame().join(first).reset_index()
    h=h[h.n.ge(2)].merge(skus[['sku_id','price_kzt']],on='sku_id').merge(outlets[['outlet_id','type']],on='outlet_id')
    h['z']=np.log1p(h.amount_kzt.clip(lower=0)/h.price_kzt*30/((end-h['first']).dt.days+1))
    h['z']=h.z-h.groupby(['sku_id','type']).z.transform('median')
    ro=pd.Index(outlets.outlet_id);co=pd.Index(skus.sku_id);matrix=h.pivot(index='outlet_id',columns='sku_id',values='z').reindex(index=ro,columns=co)
    obs=matrix.notna().to_numpy();val=matrix.fillna(0).to_numpy();rp=ro.get_indexer(pairs.outlet_id);cp=co.get_indexer(pairs.sku_id)
    out=pairs[['outlet_id','sku_id']].copy()
    for name,rank,ridge in [('global_coarse',3,10.),('global_fine',12,5.),('within_group',2,3.)]:
        pred=np.zeros(len(pairs));latent=np.zeros((len(pairs),rank))
        scopes=[np.arange(len(co))] if name!='within_group' else [np.flatnonzero(skus['group'].eq(g).to_numpy()) for g in skus['group'].unique()]
        for scope in scopes:
            mask=obs[:,scope];values=val[:,scope];f=np.random.default_rng(42).normal(0,.1,(len(scope),rank));eye=np.eye(rank)
            for _ in range(25):
                a=np.einsum('ij,jk,jl->ikl',mask,f,f)+ridge*eye;b=values@f
                u=np.linalg.solve(a,b[...,None])[...,0]
                ai=np.einsum('ij,ik,il->jkl',mask,u,u)+ridge*eye;bi=values.T@u
                f=np.linalg.solve(ai,bi[...,None])[...,0]
            a=np.einsum('ij,jk,jl->ikl',mask,f,f)+ridge*eye;b=values@f
            for local,j in enumerate(scope):
                take=np.flatnonzero(cp==j)
                if not len(take):continue
                rr=rp[take];v=f[local]
                aa=a[rr]-mask[rr,local,None,None]*np.outer(v,v)
                bb=b[rr]-mask[rr,local,None]*values[rr,local,None]*v
                encoded=np.linalg.solve(aa,bb[...,None])[...,0]
                pred[take]=encoded@v;latent[take]=encoded
        out['fv_'+name]=pred
        if name=='global_coarse':
            for k in range(rank):out[f'fv_outlet_{k}']=latent[:,k]
    return out
