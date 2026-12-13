"""Comparable product and observed repeat-order features, history only."""
import warnings
import numpy as np
import pandas as pd


def weighted_median(values, weights):
    w=np.where(np.isfinite(values),weights,0.)
    order=np.argsort(np.where(np.isfinite(values),values,np.inf),axis=1)
    x=np.take_along_axis(values,order,axis=1);w=np.take_along_axis(w,order,axis=1)
    take=(np.cumsum(w,axis=1)>=w.sum(axis=1)[:,None]/2).argmax(axis=1)
    return np.where(w.sum(axis=1)>0,x[np.arange(len(x)),take],np.nan)


def build_pet_features(outlets,skus,shipments,pairs,end):
    end=pd.Timestamp(end);s=shipments.copy();s['date']=pd.to_datetime(s.date)
    if s.date.gt(end).any():raise ValueError('Future records')
    s=s.merge(skus[['sku_id','price_kzt']],on='sku_id',validate='many_to_one')
    s['equiv']=s.amount_kzt/s.price_kzt
    positive=s.doc_type.eq('отгрузка')&s.units.gt(0)
    first=s[positive].groupby(['outlet_id','sku_id']).date.min().rename('first')
    s=s.join(first,on=['outlet_id','sku_id']);delta=(s.date-s['first']).dt.days
    s['repeat60']=s.equiv.where(delta.gt(30)&delta.le(90),0)
    s['repeat_count']=(positive&delta.gt(30)&delta.le(90)).astype(int)
    s['initial']=s.equiv.where(delta.ge(0)&delta.le(30),0)
    h=s.groupby(['outlet_id','sku_id']).agg(money=('equiv','sum'),first=('first','min'),repeat60=('repeat60','sum'),repeat_count=('repeat_count','sum'),initial=('initial','sum'))
    h['rate']=np.log1p(h.money.clip(lower=0)*30/((end-h['first']).dt.days+1))
    mature=(end-h['first']).dt.days.ge(90)
    h['no_repeat']=np.where(mature,h.repeat_count.eq(0).astype(float),np.nan)
    h['repeat_ratio']=np.where(mature,(h.repeat60.clip(lower=0)+1)/(2*h.initial.clip(lower=0)+1),np.nan)
    h['repeat_rate']=np.where(mature,np.log1p(h.repeat60.clip(lower=0)/2),np.nan)
    h=h.reset_index().merge(outlets[['outlet_id','type']],on='outlet_id',validate='many_to_one')
    h['affinity']=h.rate-h.groupby(['sku_id','type']).rate.transform('median')
    order=pd.Index(outlets.outlet_id);co=pd.Index(skus.sku_id)
    mats={c:h.pivot(index='outlet_id',columns='sku_id',values=c).reindex(index=order,columns=co).to_numpy() for c in ['rate','affinity','no_repeat','repeat_ratio','repeat_rate']}
    names=skus.name.str.lower();animal=np.where(names.str.contains('кош'),'cat',np.where(names.str.contains('собак'),'dog','none'))
    form=np.where(names.str.contains('влажный'),'wet',np.where(names.str.contains('сухой'),'dry',np.where(names.str.contains('наполнитель'),'litter',np.where(names.str.contains('лакомство'),'treat','unspecified'))))
    premium=names.str.contains('премиум').to_numpy();price=skus.price_kzt.to_numpy();mass=skus.weight_kg.to_numpy()
    out=pairs[['outlet_id','sku_id']].copy();rp=order.get_indexer(pairs.outlet_id)
    columns=['analog_affinity','analog_rate','animal_affinity','size_affinity','price_affinity','analog_support','analog_dispersion','group_no_repeat','point_no_repeat','analog_no_repeat','group_repeat_ratio','point_repeat_ratio','analog_repeat_ratio','group_repeat_rate','animal_support','premium_affinity','group_lowest_affinity','group_highest_affinity','sku_no_repeat_prior','sku_type_no_repeat_prior']
    for c in columns:out['pf_'+c]=np.nan
    for j,sku in enumerate(co):
        loc=np.flatnonzero(pairs.sku_id.to_numpy()==sku)
        if not len(loc):continue
        rr=rp[loc];group=(skus['group'].to_numpy()==skus.iloc[j]['group']);group[j]=False
        sim=group.astype(float)*np.exp(-.75*np.abs(np.log(price/price[j]))-.5*np.abs(np.log(mass/mass[j])))
        sim*=np.where(animal==animal[j],1.,.25);sim*=np.where(form==form[j],1.,.5)
        for label,ww in [('analog',sim),('animal',group.astype(float)*(animal==animal[j])),('size',group*np.exp(-np.abs(np.log(mass/mass[j])))),('price',group*np.exp(-np.abs(np.log(price/price[j])))),('premium',group.astype(float)*(premium==premium[j]))]:
            values=mats['affinity'][rr];out.loc[loc,'pf_'+label+'_affinity']=weighted_median(values,np.broadcast_to(ww,values.shape))
        for c in ['rate','no_repeat','repeat_ratio']:
            values=mats[c][rr];out.loc[loc,'pf_analog_'+c]=weighted_median(values,np.broadcast_to(sim,values.shape))
        values=mats['affinity'][rr][:,group]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            out.loc[loc,'pf_analog_dispersion']=np.nanstd(values,axis=1)
            out.loc[loc,'pf_group_lowest_affinity']=np.nanmin(values,axis=1) if values.shape[1] else np.nan
            out.loc[loc,'pf_group_highest_affinity']=np.nanmax(values,axis=1) if values.shape[1] else np.nan
            for label,mask in [('group',group),('point',np.arange(len(co))!=j)]:
                for c in ['no_repeat','repeat_ratio']:
                    out.loc[loc,'pf_'+label+'_'+c]=np.nanmean(mats[c][rr][:,mask],axis=1)
            out.loc[loc,'pf_group_repeat_rate']=np.nanmedian(mats['repeat_rate'][rr][:,group],axis=1)
        out.loc[loc,'pf_analog_support']=np.isfinite(mats['affinity'][rr][:,sim>0]).sum(axis=1)
        out.loc[loc,'pf_animal_support']=np.isfinite(mats['affinity'][rr][:,group&(animal==animal[j])]).sum(axis=1)
        donors=h[h.sku_id.eq(sku)&h.no_repeat.notna()]
        # Exact leave-current-outlet-out prior when target history exists.
        own=donors.set_index('outlet_id').no_repeat.reindex(pairs.iloc[loc].outlet_id).to_numpy();total=donors.no_repeat.sum();count=len(donors)
        out.loc[loc,'pf_sku_no_repeat_prior']=(total-np.nan_to_num(own))/(count-np.isfinite(own).astype(int)) if count>1 else np.nan
        for typ in outlets.type.unique():
            mask=(pairs.iloc[loc].outlet_id.map(outlets.set_index('outlet_id').type).to_numpy()==typ);q=donors[donors.type.eq(typ)];ow=own[mask];den=len(q)-np.isfinite(ow).astype(int)
            out.loc[loc[mask],'pf_sku_type_no_repeat_prior']=np.divide(q.no_repeat.sum()-np.nan_to_num(ow),den,out=np.full(len(den),np.nan),where=den>0)
    return out
