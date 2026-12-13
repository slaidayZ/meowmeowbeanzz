"""Fixed robust multi-task kernel, no OOF prediction used as training feature."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,pandas as pd
from scipy.linalg import solve
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.features import make_validation_index
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');args=parser.parse_args();o=p/'reports/pet_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
v=pd.read_csv(p/'reports/models/validation_predictions.csv');f=pd.read_csv(p/'data/features/pair_features.csv.gz');pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[pos].reset_index(drop=True);extra=pd.read_csv(p/'reports/history_refinement/factor_features.csv');a=a.merge(extra,on=['outlet_id','sku_id'],validate='one_to_one')
cols=['peer_money_log_reference','group_affinity_median','group_affinity_mean','group_affinity_spread','point_affinity_median','animal_affinity_median','form_affinity_median','family_affinity_median','group_quantity_affinity_median','collaborative_affinity','fv_global_coarse','fv_global_fine','fv_within_group','fv_outlet_0','fv_outlet_1','fv_outlet_2']
raw=a[cols].copy()
for c in ['area_m2','checkouts','price_kzt','min_pack','history_exposure_days','point_other_gross_units_per_30d_all','target_group_other_gross_units_per_30d_all','target_group_other_days_since_last_order','point_other_days_since_last_order']:
 raw['log_'+c]=np.log1p(a[c].clip(lower=0))
for c in ['group_profile_support','point_other_return_unit_ratio','point_other_flagged_row_share','is_key_account']:raw[c]=a[c]
y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();q=pd.read_csv(p/f'reports/history_refinement/{args.split}_ensemble_predictions.csv');baseline=np.log1p(v[['outlet_id','sku_id']].merge(q[['outlet_id','sku_id','three_views_equal']],on=['outlet_id','sku_id'],validate='one_to_one').three_views_equal.to_numpy());pred=np.zeros(len(v))
with threadpool_limits(limits=4):
 for fold in range(5):
  held=folds==fold;train=~held;impute=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);z=impute.fit_transform(raw.loc[train]);scaler=RobustScaler();z=scaler.fit_transform(z);zz=scaler.transform(impute.transform(raw.loc[held]));z=np.clip(z,-5,5);zz=np.clip(zz,-5,5)
  # Independent information sharing across SKU, group and all products.
  def kernel(x1,x2,i,j):
   base=rbf_kernel(x1,x2,gamma=.5/x1.shape[1]);same_sku=a.sku_id.to_numpy()[i,None]==a.sku_id.to_numpy()[j][None,:];same_group=a.group.to_numpy()[i,None]==a.group.to_numpy()[j][None,:];same_type=a.type.to_numpy()[i,None]==a.type.to_numpy()[j][None,:]
   return .15*base+.45*base*same_group+.3*base*same_sku+.1*same_sku+.1*base*same_type
  tr=np.flatnonzero(train);te=np.flatnonzero(held);K=kernel(z,z,tr,tr);Ktest=kernel(zz,z,te,tr);t=y[train]-ref[train];w=np.ones(len(t));coef=None
  for _ in range(9):
   coef=solve(K+np.diag(1./w),t,assume_a='pos',check_finite=False);r=t-K@coef;w=1/np.sqrt(r*r+.15**2)
  pred[held]=np.maximum(0,Ktest@coef+ref[held]);print(args.split,'robust_kernel',fold+1,flush=True)
rows=[]
for name,lp in [('robust_kernel',pred),('blend_robust_kernel',.5*pred+.5*baseline)]:
 row={'name':name,'log_mae':float(np.abs(lp-y).mean()),'groups':{g:float(np.abs(lp[v.group.eq(g)]-y[v.group.eq(g)]).mean()) for g in v.group.unique()}};rows.append(row);v[name]=np.expm1(lp);print(json.dumps(row,ensure_ascii=False),flush=True)
v.to_csv(o/(args.split+'_kernel_predictions.csv'),index=False);(o/(args.split+'_kernel_results.json')).write_text(json.dumps({'results':rows,'kernel':'0.15 RBF +0.45 group RBF +0.3 SKU RBF +0.1 same SKU +0.1 type RBF','gamma':'.5/n_features','ridge':1.,'robust_smoothing':.15,'IRLS_steps':9,'numeric_columns':list(raw.columns),'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
