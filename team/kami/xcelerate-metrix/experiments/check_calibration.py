"""Nested outlet CV for a fixed, regularized SKU/size correction; no held labels in fitting."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from metrix.features import make_validation_index
from metrix.training import prepare_frame
from metrix.evaluation import regression_metrics
start=time.perf_counter()
spec=json.loads((p/'models/selected_model.json').read_text())
fingerprint=hashlib.sha256()
for source in [p/'models/selected_model.json',p/'data/features/pair_features.csv.gz',p/'data/raw/val_pairs.csv',p/'reports/models/validation_predictions.csv',p/'reports/focus_groups/experiment_predictions.csv']+[p/'models'/m['model_file'] for m in spec['members']]:
 with source.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''): fingerprint.update(chunk)
root=p/'reports/calibration_check/reproduction'/fingerprint.hexdigest()[:16]
root.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv')
pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]))
f=f.iloc[pos].reset_index(drop=True);y=np.log1p(v.actual.to_numpy());offset=f.peer_money_log_reference.to_numpy()
X=prepare_frame(f,spec['feature_columns'],spec['categorical_columns']);focus=v.group.isin(['Корма для животных','Шоколад плиточный']).to_numpy()
alternate=pd.read_csv(p/'reports/focus_groups/experiment_predictions.csv');v=v.merge(alternate[['outlet_id','sku_id','alternate_base_item_huber']],on=['outlet_id','sku_id'],validate='one_to_one')

def fit_base(train,held):
 logs=[]
 assert set(v.outlet_id[train]).isdisjoint(v.outlet_id[held])
 for member in spec['members']:
  m=CatBoostRegressor(**member['parameters']);m.fit(X.loc[train,member['feature_columns']],y[train]-offset[train],cat_features=member['categorical_columns'])
  logs.append(np.maximum(0,m.predict(X.loc[held,member['feature_columns']])+offset[held]))
 return np.mean(logs,axis=0)

def correction(training,z_train,z_held,held,mode):
 result=np.zeros(len(held));audit=[]
 for group in ['Корма для животных','Шоколад плиточный']:
  a=np.flatnonzero(v.group.iloc[training].eq(group));b=np.flatnonzero(v.group.iloc[held].eq(group))
  skus=sorted(v.sku_id.iloc[training[a]].unique());center=float(np.median(z_train[a]));cols=['intercept']+(['size_slope'] if mode=='sku_size' else [])+(['network'] if mode=='sku_network' else [])+skus
  def design(ids,z):
   values=[np.ones(len(ids))]
   if mode=='sku_size':values.append(z-center)
   if mode=='sku_network':values.append(v.type.iloc[ids].eq('сеть').to_numpy().astype(float))
   values.extend(v.sku_id.iloc[ids].eq(sku).to_numpy().astype(float) for sku in skus)
   return np.column_stack(values)
  A=design(training[a],z_train[a]);B=design(held[b],z_held[b]);res=y[training[a]]-z_train[a]
  penalty=np.array([20.]+([30.] if mode=='sku_size' else [])+([20.] if mode=='sku_network' else [])+[30.]*len(skus))
  beta=np.zeros(A.shape[1])
  for _ in range(40):
   w=1/np.maximum(.1,np.abs(res-A@beta));beta=np.linalg.solve(A.T@(w[:,None]*A)+np.diag(penalty),A.T@(w*res))
  result[b]=np.clip(B@beta,-.35,.35)
  audit.append({'group':group,'columns':cols,'coefficients':beta.tolist(),'center':center,'n_training':len(a)})
 return result,audit

results=[];audits=[]
for split,seed,column in [('original',42,'prediction'),('alternate',137,'alternate_base_item_huber')]:
 folds=make_validation_index(v[['outlet_id','sku_id']],seed,5).fold.to_numpy()
 if split=='original': assert np.array_equal(folds,v.fold.to_numpy()), 'Audit requires original seed-42 split'
 base_log=np.log1p(v[column].to_numpy())
 corrected={mode:base_log.copy() for mode in ['sku_only','sku_size','sku_network']}
 for outer in range(5):
  train=np.flatnonzero(folds!=outer);held=np.flatnonzero(folds==outer)
  cache=root/f'{split}_outer{outer}_inner.csv'
  if cache.exists():
   inner=pd.read_csv(cache);assert inner[['outlet_id','sku_id']].equals(v.iloc[train][['outlet_id','sku_id']].reset_index(drop=True));z=inner.log_prediction.to_numpy()
  else:
   inner_folds=make_validation_index(v.iloc[train][['outlet_id','sku_id']],8675309+outer,3).fold.to_numpy();z=np.zeros(len(train))
   for fold in range(3):
    a=train[inner_folds!=fold];b=train[inner_folds==fold];z[inner_folds==fold]=fit_base(a,b)
   inner=v.iloc[train][['outlet_id','sku_id']].reset_index(drop=True).copy();inner['log_prediction']=z;inner.to_csv(cache,index=False)
  for mode in corrected:
   delta,audit=correction(train,z,base_log[held],held,mode);corrected[mode][held]=np.maximum(0,base_log[held]+delta)
   audits.append({'split':split,'fold':outer,'mode':mode,'groups':audit})
  print(split,'nested outer',outer+1,'done','seconds',round(time.perf_counter()-start,1),flush=True)
 for name,z in [('unchanged',base_log),*corrected.items()]:
  pred=np.expm1(z);v[f'{split}_{name}']=pred
  row={'split':split,'method':name,'overall':regression_metrics(v.actual,pred),'groups':{g:regression_metrics(v.actual[v.group.eq(g)],pred[v.group.eq(g)]) for g in v.group.unique()}}
  results.append(row);print(split,name,row['overall']['log_mae'],{g:round(m['log_mae'],6) for g,m in row['groups'].items()},flush=True)
 (root/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));(root/'fit_audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2));v.to_csv(root/'predictions.csv',index=False)
print('elapsed',time.perf_counter()-start,flush=True)
