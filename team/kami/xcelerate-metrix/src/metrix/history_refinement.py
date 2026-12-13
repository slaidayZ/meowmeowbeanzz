"""History-only features. Focal item's history excluded from each outlet profile."""
import warnings
import numpy as np
import pandas as pd


def build_history_refinement(outlets, skus, shipments, pairs, end):
    end = pd.Timestamp(end)
    ship = shipments.copy()
    ship['date'] = pd.to_datetime(ship.date)
    if ship.date.gt(end).any():
        raise ValueError('Future shipment')
    ship = ship.merge(skus[['sku_id', 'price_kzt', 'min_pack']], on='sku_id', validate='many_to_one')
    sale = ship.doc_type.eq('отгрузка') & ship.units.gt(0)
    # Monetary equivalents provide an alternative to suspicious recorded quantities.
    ship['equiv'] = ship.amount_kzt / ship.price_kzt
    pos = ship.loc[sale].copy()
    pos['gap'] = pos.sort_values('date').groupby(['outlet_id','sku_id']).date.diff().dt.days
    h = pos.groupby(['outlet_id','sku_id']).agg(first=('date','min'),last=('date','max'),orders=('date','nunique'),
        median_batch=('equiv','median'),mean_batch=('equiv','mean'),std_batch=('equiv','std'),
        median_gap=('gap','median'),median_packs=('units','median'))
    net = ship.groupby(['outlet_id','sku_id']).equiv.sum().reindex(h.index)
    h['all_rate'] = net.clip(lower=0)*30/((end-h['first']).dt.days+1)
    span = (h['last']-h['first']).dt.days
    h['active_rate'] = net.clip(lower=0)*30/(span+30)
    h['batch_cv'] = h.std_batch/h.mean_batch.clip(lower=.001)
    h['recency'] = (end-h['last']).dt.days
    h['overdue'] = h.recency / h.median_gap.clip(lower=7)
    h['log_orders'] = np.log1p(h.orders)
    h['log_batch'] = np.log1p(h.median_batch.clip(lower=0))
    h['log_active_rate'] = np.log1p(h.active_rate)
    h['log_rate'] = np.log1p(h.all_rate)
    h['log_gap'] = np.log1p(h.median_gap)
    h['recency_fraction'] = h.recency/((end-h['first']).dt.days+1)
    for d in [60,90,180]:
        recent = ship.loc[ship.date.gt(end-pd.Timedelta(days=d))].groupby(['outlet_id','sku_id']).equiv.sum()
        h[f'recent{d}'] = recent.reindex(h.index).fillna(0).clip(lower=0)*30/np.minimum(d,(end-h['first']).dt.days+1)
        h[f'log_recent{d}'] = np.log1p(h[f'recent{d}'])
    h['recent_shift'] = h.log_recent90-h.log_rate
    h['active_shift'] = h.log_active_rate-h.log_rate
    monthly = ship.assign(month=ship.date.dt.to_period('M')).groupby(['outlet_id','sku_id','month']).equiv.sum()
    h['month_std'] = monthly.clip(lower=0).groupby(['outlet_id','sku_id']).std()/monthly.groupby(['outlet_id','sku_id']).mean().clip(lower=.001)
    h=h.reset_index().merge(outlets[['outlet_id','type']],on='outlet_id',validate='many_to_one')
    h=h.merge(skus[['sku_id','group','min_pack','price_kzt']],on='sku_id',validate='many_to_one')
    h['pack_batch_ratio'] = h.median_batch/h.min_pack
    # Historical type/sku centres, not validation answers.
    for col in ['log_rate','log_active_rate','log_recent60','log_recent90','log_recent180','log_batch']:
        h[col+'_affinity']=h[col]-h.groupby(['sku_id','type'])[col].transform('median')
    order=pd.Index(outlets.outlet_id);items=pd.Index(skus.sku_id)
    fields=['log_rate_affinity','log_active_rate_affinity','log_recent60_affinity','log_recent90_affinity','log_recent180_affinity',
        'log_batch_affinity','log_orders','log_gap','batch_cv','overdue','recency_fraction','recent_shift','active_shift','month_std','pack_batch_ratio']
    matrices={c:h.pivot(index='outlet_id',columns='sku_id',values=c).reindex(index=order,columns=items).to_numpy() for c in fields}
    out=pairs[['outlet_id','sku_id']].copy();rp=order.get_indexer(pairs.outlet_id)
    for field in fields:
        for scope in ['group','point']:
            out[f'hr_{scope}_{field}']=np.nan
    out['hr_group_repeated_share']=np.nan
    out['hr_peer_size_log_rate']=np.nan
    out['hr_peer_profile_log_rate']=np.nan
    # Repeated histories only for donor targets, to avoid one-off shipment rate inflation.
    donor=h[h.orders.ge(2)].copy()
    od=outlets.set_index('outlet_id').reindex(order)
    size=np.log1p(od.area_m2.fillna(od.area_m2.median()).to_numpy())
    checks=np.log1p(od.checkouts.fillna(od.checkouts.median()).to_numpy())
    allmat=matrices['log_rate_affinity']
    for j,sku in enumerate(items):
        loc=np.flatnonzero(pairs.sku_id.to_numpy()==sku)
        if not len(loc):continue
        rows=rp[loc];mask=(skus['group'].to_numpy()==skus.iloc[j]['group']);mask[j]=False
        for scope,m in [('group',mask),('point',np.arange(len(items))!=j)]:
            for field in fields:
                values=matrices[field][rows][:,m]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    med=np.nanmedian(values,axis=1)
                out.loc[loc,f'hr_{scope}_{field}']=med
        ns=matrices['log_orders'][rows][:,mask]
        out.loc[loc,'hr_group_repeated_share']=np.where(np.isfinite(ns).sum(axis=1)>0,(ns>=np.log1p(2)).sum(axis=1)/np.maximum(1,np.isfinite(ns).sum(axis=1)),np.nan)
        donors=donor[donor.sku_id.eq(sku)]
        dr=order.get_indexer(donors.outlet_id);dy=donors.log_rate.to_numpy()
        if not len(dr):continue
        # Similarity uses other SKU profiles only; the target column is removed.
        other=np.arange(len(items))!=j
        for start in range(0,len(rows),200):
            rr=rows[start:start+200]
            same=od.type.to_numpy()[rr,None]==od.type.to_numpy()[dr][None,:]
            dsize=np.abs(size[rr,None]-size[dr][None,:])+.5*np.abs(checks[rr,None]-checks[dr][None,:])
            delta=allmat[rr][:,other][:,None,:]-allmat[dr][:,other][None,:,:]
            common=np.isfinite(delta).sum(axis=2)
            dist=np.nansum(np.abs(delta),axis=2)/np.maximum(1,common)
            locality=od.locality.to_numpy()[rr,None]==od.locality.to_numpy()[dr][None,:]
            wsize=np.exp(-dsize)*np.where(same,1.,.08)*np.where(locality,1.3,1.)
            wprofile=wsize*np.exp(-1.5*np.where(common>=2,dist,1.5))
            for weights,col in [(wsize,'hr_peer_size_log_rate'),(wprofile,'hr_peer_profile_log_rate')]:
                weights[rr[:,None]==dr[None,:]]=0
                # Limit influence of distant donors; fixed top 30 and weighted median.
                nearest=np.argsort(weights,axis=1)[:,-min(30,len(dr)):]
                vals=dy[nearest];ww=np.take_along_axis(weights,nearest,axis=1)
                sort=np.argsort(vals,axis=1);vals=np.take_along_axis(vals,sort,axis=1);ww=np.take_along_axis(ww,sort,axis=1)
                chosen=(np.cumsum(ww,axis=1)>=ww.sum(axis=1)[:,None]/2).argmax(axis=1)
                pred=vals[np.arange(len(rr)),chosen]
                out.loc[loc[start:start+200],col]=np.where(ww.sum(axis=1)>0,pred,np.nan)
    return out
