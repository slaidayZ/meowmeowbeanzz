from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.features import build_pair_features
from metrix.domain_features import build_domain_features
from metrix.collaborative import build_collaborative_features
from metrix.item_profiles import build_item_profiles
from metrix.training import IMPROVED_COLUMNS
from pet_launch_features import build_pet_features
start=time.perf_counter();o=p/'reports/pet_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);outlets=pd.read_csv(p/'data/processed/outlets_clean.csv');skus=pd.read_csv(p/'data/raw/skus.csv');s=pd.read_csv(p/'data/processed/shipments_clean.csv',parse_dates=['date']);config=json.loads((p/'config.json').read_text())
first=s[s.doc_type.eq('отгрузка')&s.units.gt(0)].groupby(['outlet_id','sku_id']).date.min().rename('first').reset_index();frames=[];audit=[]
for month in ['2026-06','2026-07','2026-08','2026-09']:
 launch=pd.Period(month,'M');cutoff=launch.start_time-pd.Timedelta(days=1);target_start=(launch+1).start_time;target_end=min((launch+2).end_time.normalize(),pd.Timestamp(config['history_end']))
 oo=outlets[pd.to_datetime(outlets.opened_at).fillna(pd.Timestamp('1900-01-01')).le(cutoff)].copy()
 pairs=first[first['first'].dt.to_period('M').eq(launch)&first.outlet_id.isin(oo.outlet_id)][['outlet_id','sku_id']].reset_index(drop=True)
 hist=s[s.date.le(cutoff)&s.outlet_id.isin(oo.outlet_id)].copy();cc={**config,'history_end':str(cutoff.date())}
 base,_=build_pair_features(oo,skus,hist,cc);base=pairs.merge(base,on=['outlet_id','sku_id'],validate='one_to_one')
 domain=build_domain_features(oo,skus,hist,pairs,str(cutoff.date()));domain=domain.drop(columns=[c for c in domain if c in base and c not in ['outlet_id','sku_id']]);base=base.merge(domain,on=['outlet_id','sku_id'],validate='one_to_one')
 cf=build_collaborative_features(oo,skus,hist,pairs,base.peer_money_log_reference.to_numpy(),str(cutoff.date()),42);base=base.merge(cf,on=['outlet_id','sku_id'],validate='one_to_one')
 items=build_item_profiles(oo,skus,hist,pairs,str(cutoff.date()));base=base.merge(items,on=['outlet_id','sku_id'],validate='one_to_one')
 pf=build_pet_features(oo,skus,hist,pairs,str(cutoff.date()));base=base.merge(pf,on=['outlet_id','sku_id'],validate='one_to_one')
 # Observed repeat shipments for KNOWN first placements, not zeros assigned to unstocked pairs.
 future=s[s.date.between(target_start,target_end)].merge(skus[['sku_id','price_kzt']],on='sku_id');future['trusted_equiv']=np.where(future.quantity_price_flag,future.amount_kzt/future.price_kzt,future.units)
 targets=future.groupby(['outlet_id','sku_id']).trusted_equiv.sum().clip(lower=0)
 idx=pd.MultiIndex.from_frame(pairs);base['historical_target']=targets.reindex(idx).fillna(0).to_numpy()/2
 base['cohort']=month;base['cutoff']=str(cutoff.date());frames.append(base)
 record={'cohort':month,'cutoff':str(cutoff.date()),'target_start':str(target_start.date()),'target_end':str(target_end.date()),'pairs':len(base),'zeros':int(base.historical_target.eq(0).sum()),'feature_records_not_after_cutoff':bool(hist.date.le(cutoff).all()),'first_placement_not_in_feature_history':not idx.isin(pd.MultiIndex.from_frame(hist[['outlet_id','sku_id']])).any()};audit.append(record);print(record,flush=True)
 pd.concat(frames,ignore_index=True).to_csv(o/'historical_launch_features.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 (o/'launch_audit.json').write_text(json.dumps({'cohorts':audit,'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
print('Done',len(pd.concat(frames)),time.perf_counter()-start,flush=True)
