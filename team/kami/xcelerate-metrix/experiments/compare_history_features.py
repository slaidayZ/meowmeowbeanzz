from pathlib import Path
import sys,json,time,argparse
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
from history_refinement_features import build_history_refinement
from factor_view_features import build_factor_views
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');parser.add_argument('--models',nargs='*');args=parser.parse_args()
o=p/'reports/history_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv');index=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]);pos=index.get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]))
a=f.iloc[pos].reset_index(drop=True)
if True:
 e=build_history_refinement(pd.read_csv(p/'data/raw/outlets.csv'),pd.read_csv(p/'data/raw/skus.csv'),pd.read_csv(p/'data/processed/shipments_clean.csv'),v[['outlet_id','sku_id']],'2026-11-29');e.to_csv(o/'extra.csv',index=False);print('Features ready',len(e.columns)-2,'seconds',time.perf_counter()-start,flush=True)
e=pd.read_csv(o/'extra.csv');a=a.merge(e,on=['outlet_id','sku_id'],validate='one_to_one');extra=list(e.columns[2:]);wide=json.loads((p/'models/selected_model.json').read_text())['feature_columns'];allcols=[c for c in f if c not in ['outlet_id','rep_id']]
cats=[c for c in a if a[c].dtype=='object' and c not in ['outlet_id','rep_id']]

factor=build_factor_views(pd.read_csv(p/'data/raw/outlets.csv'),pd.read_csv(p/'data/raw/skus.csv'),pd.read_csv(p/'data/processed/shipments_clean.csv'),v[['outlet_id','sku_id']],'2026-11-29');a=a.merge(factor,on=['outlet_id','sku_id'],validate='one_to_one');factorcols=list(factor.columns[2:])
a=prepare_frame(a,list(a.columns),cats)
y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy()
if args.split=='original':benchmark=np.log1p(v.prediction.to_numpy())
else:
 q=pd.read_csv(p/'reports/focus_groups/experiment_predictions.csv');benchmark=np.log1p(v[['outlet_id','sku_id']].merge(q[['outlet_id','sku_id','alternate_base_item_huber']],on=['outlet_id','sku_id'],validate='one_to_one').alternate_base_item_huber.to_numpy())
params=dict(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False)
specs=[('factor_views',IMPROVED_COLUMNS+factorcols,{}),('wide_factor_views',wide+factorcols,{}),('combined_history',IMPROVED_COLUMNS+extra+factorcols,{}),('rich_history',IMPROVED_COLUMNS+extra,{}),('wide_history',wide+extra,{}),('all_existing',allcols,{}),('history_huber',IMPROVED_COLUMNS+extra,{'loss_function':'Huber:delta=0.5'}),('wide_regularized',wide+extra,{'iterations':1400,'depth':4,'learning_rate':.025,'l2_leaf_reg':25})]
if args.models:specs=[s for s in specs if s[0] in args.models]
v['benchmark_log']=benchmark;v['experiment_fold']=folds;results=[]
for name,columns,over in specs:
 pred=np.zeros(len(v))
 for fold in range(5):
  held=folds==fold;m=CatBoostRegressor(**{**params,**over});m.fit(a.loc[~held,columns],y[~held]-ref[~held],cat_features=[c for c in columns if c in cats]);pred[held]=np.maximum(0,m.predict(a.loc[held,columns])+ref[held]);print(args.split,name,fold+1,flush=True)
 v[name]=np.expm1(pred)
 for method,lp in [(name,pred),('blend_'+name,.5*pred+.5*benchmark)]:
  row={'name':method,'log_mae':float(np.mean(np.abs(lp-y))),'groups':{g:float(np.mean(np.abs(lp[v.group.eq(g)]-y[v.group.eq(g)]))) for g in v.group.unique()}};results.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 v.to_csv(o/(args.split+'_'+('_'.join(args.models) if args.models else 'all')+'_predictions.csv'),index=False);(o/(args.split+'_'+('_'.join(args.models) if args.models else 'all')+'_results.json')).write_text(json.dumps({'results':results,'params':params,'specifications':[{'name':n,'columns':cs,'overrides':ov} for n,cs,ov in specs],'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
