from pathlib import Path
import sys,json,time,argparse
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');parser.add_argument('--models',nargs='*');args=parser.parse_args();o=p/'reports/pet_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
v=pd.read_csv(p/'reports/models/validation_predictions.csv');f=pd.read_csv(p/'data/features/pair_features.csv.gz');pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[pos].reset_index(drop=True)
hr=pd.read_csv(p/'reports/history_refinement/extra.csv');fv=pd.read_csv(p/'reports/history_refinement/factor_features.csv');a=a.merge(hr,on=['outlet_id','sku_id'],validate='one_to_one').merge(fv,on=['outlet_id','sku_id'],validate='one_to_one');base=IMPROVED_COLUMNS+list(hr.columns[2:])+list(fv.columns[2:])
for c in ['sku_id','group','product_family','product_animal','product_form']:a['cross_type_'+c]=a.type.astype(str)+'|'+a[c].astype(str)
cross=[c for c in a if c.startswith('cross_type_')]+['rep_id'];cat=[c for c in base+cross if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat)
y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();q=pd.read_csv(p/f'reports/history_refinement/{args.split}_ensemble_predictions.csv');benchmark=np.log1p(v[['outlet_id','sku_id']].merge(q[['outlet_id','sku_id','three_views_equal']],on=['outlet_id','sku_id'],validate='one_to_one').three_views_equal.to_numpy())
params=dict(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False)
specs=[('ctr_rich',base,{'simple_ctr':['Borders:TargetBorderCount=5:Prior=0.5','Counter:Prior=0.5'],'max_ctr_complexity':1}),('category_interactions',base+cross,{}),('asymmetric',base,{'grow_policy':'Depthwise','depth':4,'min_data_in_leaf':25,'l2_leaf_reg':20})]
if args.models:specs=[s for s in specs if s[0] in args.models]
rows=[];v['benchmark']=np.expm1(benchmark)
for name,columns,over in specs:
 pred=np.zeros(len(v))
 for fold in range(5):
  held=folds==fold;m=CatBoostRegressor(**{**params,**over});m.fit(a.loc[~held,columns],y[~held]-ref[~held],cat_features=[c for c in columns if c in cat]);pred[held]=np.maximum(0,m.predict(a.loc[held,columns])+ref[held]);print(args.split,name,fold+1,flush=True)
 for method,lp in [(name,pred),('blend_'+name,.5*pred+.5*benchmark)]:
  row={'name':method,'log_mae':float(np.abs(lp-y).mean()),'groups':{g:float(np.abs(lp[v.group.eq(g)]-y[v.group.eq(g)]).mean()) for g in v.group.unique()}};rows.append(row);v[method]=np.expm1(lp);print(json.dumps(row,ensure_ascii=False),flush=True)
 suffix='_'.join(args.models) if args.models else 'all';v.to_csv(o/(args.split+'_'+suffix+'_structure_predictions.csv'),index=False);(o/(args.split+'_'+suffix+'_structure_results.json')).write_text(json.dumps({'results':rows,'params':params,'specs':[{'name':n,'columns':c,'overrides':ov} for n,c,ov in specs],'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
