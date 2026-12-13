from pathlib import Path
import sys,json,time,argparse
import numpy as np,pandas as pd
from catboost import CatBoostRegressor,CatBoostClassifier
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
from pet_launch_features import build_pet_features
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');parser.add_argument('--models',nargs='*');args=parser.parse_args();o=p/'reports/pet_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
v=pd.read_csv(p/'reports/models/validation_predictions.csv');f=pd.read_csv(p/'data/features/pair_features.csv.gz');idx=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[idx].reset_index(drop=True)
if True:
 e=build_pet_features(pd.read_csv(p/'data/raw/outlets.csv'),pd.read_csv(p/'data/raw/skus.csv'),pd.read_csv(p/'data/processed/shipments_clean.csv'),v[['outlet_id','sku_id']],'2026-11-29');e.to_csv(o/'pet_features.csv',index=False)
e=pd.read_csv(o/'pet_features.csv');a=a.merge(e,on=['outlet_id','sku_id'],validate='one_to_one');pf=list(e.columns[2:])
hr=pd.read_csv(p/'reports/history_refinement/extra.csv');fv=pd.read_csv(p/'reports/history_refinement/factor_features.csv');a=a.merge(hr,on=['outlet_id','sku_id'],validate='one_to_one').merge(fv,on=['outlet_id','sku_id'],validate='one_to_one');rich=IMPROVED_COLUMNS+list(hr.columns[2:])+list(fv.columns[2:])+pf;base=IMPROVED_COLUMNS+pf
cat=[c for c in base if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat)
folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();assert v.assign(experiment_fold=folds).groupby('outlet_id').experiment_fold.nunique().eq(1).all()
y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();q=pd.read_csv(p/f'reports/history_refinement/{args.split}_ensemble_predictions.csv');bm=v[['outlet_id','sku_id']].merge(q[['outlet_id','sku_id','three_views_equal','production']],on=['outlet_id','sku_id'],validate='one_to_one');benchmark=np.log1p(bm.three_views_equal.to_numpy());production=np.log1p(bm.production.to_numpy())
params=dict(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False)
h=pd.read_csv(p/'reports/pet_refinement/historical_launch_features.csv.gz');h=prepare_frame(h,list(h.columns),cat);hy=np.log1p(h.historical_target.to_numpy());href=h.peer_money_log_reference.to_numpy()
specs=['analog_general','analog_combined','transfer_reference','joint_launches','pet_joint_specialist']
if args.models:specs=[s for s in specs if s in args.models]
v['benchmark']=np.expm1(benchmark);v['production']=np.expm1(production);v['experiment_fold']=folds;results=[];audit=[]
for name in specs:
 pred=benchmark.copy() if name=='pet_joint_specialist' else np.zeros(len(v));columns=rich if name=='analog_combined' else base
 for fold in range(5):
  held=folds==fold;training=~held;ho=v.loc[held,'outlet_id'].unique();allowed=~h.outlet_id.isin(ho).to_numpy();assert not set(h.loc[allowed,'outlet_id'])&set(ho)
  x=a[columns].copy()
  if name=='transfer_reference':
   hist=CatBoostRegressor(**{**params,'iterations':650,'l2_leaf_reg':20});hist.fit(h.loc[allowed,base],hy[allowed]-href[allowed],cat_features=cat);x['historical_launch_log_prediction']=np.maximum(0,hist.predict(a[base])+ref)
   classifier=CatBoostClassifier(iterations=500,depth=4,learning_rate=.035,l2_leaf_reg=20,thread_count=4,loss_function='Logloss',random_seed=42,allow_writing_files=False,verbose=False);classifier.fit(h.loc[allowed,base],h.loc[allowed,'historical_target'].eq(0).astype(int),cat_features=cat);x['historical_no_repeat_probability']=classifier.predict_proba(a[base])[:,1]
  if name in ['joint_launches','pet_joint_specialist']:
   if name=='pet_joint_specialist':
    training=training&a.group.eq('Корма для животных').to_numpy();held=held&a.group.eq('Корма для животных').to_numpy();allowed=allowed&h.group.eq('Корма для животных').to_numpy()
   xx=pd.concat([x.loc[training],h.loc[allowed,columns]],ignore_index=True);yy=np.r_[y[training]-ref[training],hy[allowed]-href[allowed]];weights=np.r_[np.ones(training.sum()),np.full(allowed.sum(),.15 if name=='joint_launches' else .3)]
   over={'depth':4,'iterations':750,'l2_leaf_reg':20} if name=='pet_joint_specialist' else {}
   m=CatBoostRegressor(**{**params,**over});m.fit(xx,yy,cat_features=cat,sample_weight=weights)
  else:
   m=CatBoostRegressor(**params);m.fit(x.loc[training],y[training]-ref[training],cat_features=cat)
  lp=np.maximum(0,m.predict(x.loc[held])+ref[held]);pred[held]=lp
  audit.append({'method':name,'fold':fold,'historical_pairs':int(allowed.sum()),'validation_train_pairs':int(training.sum()),'held_pairs':int(held.sum()),'historical_held_outlet_overlap':0});print(args.split,name,fold+1,flush=True)
 v[name]=np.expm1(pred)
 for method,lp in [(name,pred),('blend_'+name,.5*pred+.5*benchmark)]:
  row={'name':method,'log_mae':float(np.mean(np.abs(lp-y))),'groups':{g:float(np.mean(np.abs(lp[v.group.eq(g)]-y[v.group.eq(g)]))) for g in v.group.unique()}};results.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 suffix='_'.join(args.models) if args.models else 'all';v.to_csv(o/(args.split+'_'+suffix+'_predictions.csv'),index=False);(o/(args.split+'_'+suffix+'_results.json')).write_text(json.dumps({'results':results,'params':params,'audit':audit,'base_columns':base,'rich_columns':rich,'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
