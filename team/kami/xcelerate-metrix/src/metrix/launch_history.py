"""Rebuild historical first-placement tasks with features strictly before placement."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from metrix.features import build_pair_features
from metrix.domain_features import build_domain_features
from metrix.collaborative import build_collaborative_features
from metrix.item_profiles import build_item_profiles
from metrix.pet_features import build_pet_features


def load_launch_history(config):
    p=config['paths'];cache=p['features_dir']/'historical_launch_features.csv.gz';meta=cache.with_suffix('.json')
    digest=hashlib.sha256(json.dumps({k:v for k,v in config.items() if k!='paths'},sort_keys=True).encode())
    for source in [p['processed_dir']/'shipments_clean.csv',p['processed_dir']/'outlets_clean.csv',p['data_dir']/'skus.csv']+[Path(__file__).parent/n for n in ['launch_history.py','features.py','domain_features.py','collaborative.py','item_profiles.py','pet_features.py']]:
        digest.update(source.read_bytes())
    fingerprint=digest.hexdigest()
    if cache.exists() and meta.exists():
        saved=json.loads(meta.read_text())
        if saved.get('fingerprint')==fingerprint and saved.get('data_sha256')==hashlib.sha256(cache.read_bytes()).hexdigest():
            return pd.read_csv(cache)
    outlets=pd.read_csv(p['processed_dir']/'outlets_clean.csv');skus=pd.read_csv(p['data_dir']/'skus.csv');ship=pd.read_csv(p['processed_dir']/'shipments_clean.csv',parse_dates=['date'])
    first=ship[ship.doc_type.eq('отгрузка')&ship.units.gt(0)].groupby(['outlet_id','sku_id']).date.min().rename('first').reset_index()
    end=pd.Timestamp(config['history_end']);frames=[];audit=[]
    for launch in pd.period_range(end.to_period('M')-5,end.to_period('M')-2,freq='M'):
        cutoff=launch.start_time-pd.Timedelta(days=1);target_start=(launch+1).start_time;target_end=min((launch+2).end_time.normalize(),end)
        known=outlets[pd.to_datetime(outlets.opened_at).fillna(pd.Timestamp('1900-01-01')).le(cutoff)].copy()
        pairs=first[first['first'].dt.to_period('M').eq(launch)&first.outlet_id.isin(known.outlet_id)][['outlet_id','sku_id']].reset_index(drop=True)
        history=ship[ship.date.le(cutoff)&ship.outlet_id.isin(known.outlet_id)].copy()
        if pairs.empty:continue
        cfg={**config,'history_end':str(cutoff.date())};base,_=build_pair_features(known,skus,history,cfg);base=pairs.merge(base,on=['outlet_id','sku_id'],validate='one_to_one')
        domain=build_domain_features(known,skus,history,pairs,cutoff);domain=domain.drop(columns=[c for c in domain if c in base and c not in ['outlet_id','sku_id']]);base=base.merge(domain,on=['outlet_id','sku_id'],validate='one_to_one')
        base=base.merge(build_collaborative_features(known,skus,history,pairs,base.peer_money_log_reference.to_numpy(),cutoff,config['seed']),on=['outlet_id','sku_id'],validate='one_to_one')
        base=base.merge(build_item_profiles(known,skus,history,pairs,cutoff),on=['outlet_id','sku_id'],validate='one_to_one')
        base=base.merge(build_pet_features(known,skus,history,pairs,cutoff),on=['outlet_id','sku_id'],validate='one_to_one')
        future=ship[ship.date.between(target_start,target_end)].merge(skus[['sku_id','price_kzt']],on='sku_id');future['trusted_equiv']=np.where(future.quantity_price_flag,future.amount_kzt/future.price_kzt,future.units)
        targets=future.groupby(['outlet_id','sku_id']).trusted_equiv.sum().clip(lower=0);idx=pd.MultiIndex.from_frame(pairs)
        if idx.isin(pd.MultiIndex.from_frame(history[['outlet_id','sku_id']])).any():raise ValueError('История целевой новой пары попала в обучающий срез.')
        base['historical_target']=targets.reindex(idx).fillna(0).to_numpy()/2;base['cohort']=str(launch);base['cutoff']=str(cutoff.date());frames.append(base)
        audit.append({'cohort':str(launch),'cutoff':str(cutoff.date()),'target_start':str(target_start.date()),'target_end':str(target_end.date()),'pairs':len(base),'zeros':int(base.historical_target.eq(0).sum()),'no_focal_history':True})
        print(f'Исторические постановки: {launch}, {len(base)} пар.',flush=True)
    if not frames:raise ValueError('Не удалось построить исторические первые поставки.')
    result=pd.concat(frames,ignore_index=True);result.to_csv(cache,index=False,compression={'method':'gzip','mtime':0})
    meta.write_text(json.dumps({'fingerprint':fingerprint,'data_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),'cohorts':audit},ensure_ascii=False,indent=2)+'\n')
    return result
