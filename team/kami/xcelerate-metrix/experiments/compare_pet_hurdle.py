"""Pet hurdle with train-only smoothed SKU zero priors and pooled positive quantiles."""
from pathlib import Path
import sys,json,argparse,time
import numpy as np,pandas as pd
from catboost import CatBoostClassifier,CatBoostRegressor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');args=parser.parse_args();o=p/'reports/pet_refinement/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
v=pd.read_csv(p/'reports/models/validation_predictions.csv');f=pd.read_csv(p/'data/features/pair_features.csv.gz');pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[pos].reset_index(drop=True)
cols=IMPROVED_COLUMNS.copy()
for file in [p/'reports/history_refinement/extra.csv',p/'reports/history_refinement/factor_features.csv',p/'reports/pet_refinement/pet_features.csv']:
 e=pd.read_csv(file);a=a.merge(e,on=['outlet_id','sku_id'],validate='one_to_one');cols+=list(e.columns[2:])
cat=[c for c in cols if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat);x=a[cols];y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();q=pd.read_csv(p/f'reports/history_refinement/{args.split}_ensemble_predictions.csv');baseline=v[['outlet_id','sku_id']].merge(q[['outlet_id','sku_id','three_views_equal','production']],on=['outlet_id','sku_id'],validate='one_to_one');bm=np.log1p(baseline.three_views_equal.to_numpy());prod=np.log1p(baseline.production.to_numpy());pet=v.group.eq('Корма для животных').to_numpy();pred=bm.copy();prob=np.zeros(len(v));params=dict(thread_count=4,random_seed=42,allow_writing_files=False,verbose=False);alphas=np.array([.1,.25,.5,.75]);audits=[]
for fold in range(5):
 held=folds==fold;train=~held;positive=train&(y>0)
 classifier=CatBoostClassifier(**params,iterations=500,depth=3,learning_rate=.03,l2_leaf_reg=20,loss_function='Logloss');classifier.fit(x.loc[train],(y[train]==0).astype(int),cat_features=cat);cp=classifier.predict_proba(x.loc[held])[:,1]
 t=v.loc[train,['sku_id','group']].copy();t['zero']=(y[train]==0).astype(float);glob=(t.zero.sum()+1)/(len(t)+20);groups=t.groupby('group').zero.agg(['sum','size']);gp=(groups['sum']+20*glob)/(groups['size']+20);sku=t.groupby(['sku_id','group']).zero.agg(['sum','size']).reset_index();sku['p']=(sku['sum']+15*sku['group'].map(gp))/(sku['size']+15);pp=v.loc[held,['sku_id','group']].merge(sku[['sku_id','p']],on='sku_id',how='left',validate='many_to_one').p.fillna(glob).to_numpy();pz=(cp+pp)/2;prob[held]=pz
 m=CatBoostRegressor(**params,iterations=650,depth=4,learning_rate=.035,l2_leaf_reg=20,loss_function='MultiQuantile:alpha=0.1,0.25,0.5,0.75');m.fit(x.loc[positive],y[positive]-ref[positive],cat_features=cat);quantiles=np.sort(np.maximum(0,m.predict(x.loc[held])+ref[held,None]),axis=1)
 target=np.clip((.5-pz)/(1-pz),0,.5);lp=np.array([np.interp(level,np.r_[0,alphas],np.r_[0,qv]) for level,qv in zip(target,quantiles)]);heldidx=np.flatnonzero(held);selected=pet[heldidx];pred[heldidx[selected]]=lp[selected]
 audits.append({'fold':fold,'positive_train':int(positive.sum()),'zero_train':int((train&(y==0)).sum()),'zero_probability_mean_pet':float(pz[selected].mean())});print(args.split,'smoothed_hurdle',fold+1,flush=True)
rows=[]
for name,lp in [('smoothed_hurdle',pred),('blend_smoothed_hurdle',np.where(pet,(pred+prod)/2,bm))]:
 row={'name':name,'log_mae':float(abs(lp-y).mean()),'groups':{g:float(abs(lp[v.group.eq(g)]-y[v.group.eq(g)]).mean()) for g in v.group.unique()}};rows.append(row);v[name]=np.expm1(lp);print(json.dumps(row,ensure_ascii=False),flush=True)
v['hurdle_zero_probability']=prob;v.to_csv(o/(args.split+'_hurdle_predictions.csv'),index=False);(o/(args.split+'_hurdle_results.json')).write_text(json.dumps({'results':rows,'audits':audits,'alphas':alphas.tolist(),'columns':cols,'positive_quantile_iterations':650,'depth':4,'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
