from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd
from catboost import CatBoostRegressor,CatBoostClassifier
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()));sys.path.insert(0,str((p/'experiments').resolve()))
from pet_research_inputs import require_case_inputs
require_case_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame,predict_saved_model
from history_refinement_features import build_history_refinement
from factor_view_features import build_factor_views
from pet_launch_features import build_pet_features
start=time.perf_counter();o=p/'reports/pet_refinement';d=p/'reports/pet_refinement';d.mkdir(parents=True,exist_ok=True);modeldir=d/'candidate_models';modeldir.mkdir(exist_ok=True)
v=pd.read_csv(p/'reports/models/validation_predictions.csv');test=pd.read_csv(p/'data/raw/test_pairs.csv');pairs=pd.concat([v[['outlet_id','sku_id']],test[['outlet_id','sku_id']]],ignore_index=True);f=pd.read_csv(p/'data/features/pair_features.csv.gz');idx=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(pairs));assert (idx>=0).all();a=f.iloc[idx].reset_index(drop=True);outlets=pd.read_csv(p/'data/raw/outlets.csv');skus=pd.read_csv(p/'data/raw/skus.csv');s=pd.read_csv(p/'data/processed/shipments_clean.csv')
pf=build_pet_features(outlets,skus,s,pairs,'2026-11-29');hr=build_history_refinement(outlets,skus,s,pairs,'2026-11-29');fv=build_factor_views(outlets,skus,s,pairs,'2026-11-29')
for got,file in [(pf,o/'pet_features.csv'),(hr,p/'reports/history_refinement/extra.csv'),(fv,p/'reports/history_refinement/factor_features.csv')]:pd.testing.assert_frame_equal(got.iloc[:len(v)].reset_index(drop=True),pd.read_csv(file),check_dtype=False,atol=1e-10,rtol=1e-10)
for extra in [pf,hr,fv]:a=a.merge(extra,on=['outlet_id','sku_id'],validate='one_to_one')
base=IMPROVED_COLUMNS+list(pf.columns[2:]);rich=IMPROVED_COLUMNS+list(hr.columns[2:])+list(fv.columns[2:])+list(pf.columns[2:]);cat=[c for c in base if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat);n=len(v);y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();h=pd.read_csv(o/'historical_launch_features.csv.gz');h=prepare_frame(h,list(h.columns),cat);hy=np.log1p(h.historical_target);href=h.peer_money_log_reference.to_numpy();common=dict(thread_count=4,random_seed=42,allow_writing_files=False,verbose=False)
checks=[]
def save_predict(model,file,X,kind=CatBoostRegressor):
 model.save_model(str(modeldir/file));loaded=kind();loaded.load_model(str(modeldir/file));pred=model.predict(X) if kind is CatBoostRegressor else model.predict_proba(X)
 actual=loaded.predict(X) if kind is CatBoostRegressor else loaded.predict_proba(X);np.testing.assert_allclose(pred,actual,rtol=1e-12,atol=1e-12);checks.append(file);return pred
historic=CatBoostRegressor(**common,iterations=650,depth=5,learning_rate=.035,l2_leaf_reg=20,loss_function='MAE');historic.fit(h[base],hy-href,cat_features=cat);hpred=save_predict(historic,'historic_launch.cbm',a[base]);x=a[base].copy();x['historical_launch_log_prediction']=np.maximum(0,hpred+ref)
c=CatBoostClassifier(**common,iterations=500,depth=4,learning_rate=.035,l2_leaf_reg=20,loss_function='Logloss');c.fit(h[base],h.historical_target.eq(0).astype(int),cat_features=cat);x['historical_no_repeat_probability']=save_predict(c,'historic_no_repeat.cbm',a[base],CatBoostClassifier)[:,1]
m=CatBoostRegressor(**common,iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,loss_function='MAE');m.fit(x.iloc[:n],y-ref[:n],cat_features=cat);transfer=np.maximum(0,save_predict(m,'transfer.cbm',x.iloc[n:])+ref[n:])
classifier=CatBoostClassifier(**common,iterations=500,depth=3,learning_rate=.03,l2_leaf_reg=20,loss_function='Logloss');classifier.fit(a.iloc[:n][rich],(y==0).astype(int),cat_features=cat);cp=save_predict(classifier,'new_placement_zero.cbm',a.iloc[n:][rich],CatBoostClassifier)[:,1]
t=v[['sku_id','group']].copy();t['zero']=(y==0).astype(float);glob=(t.zero.sum()+1)/(len(t)+20);g=t.groupby('group').zero.agg(['sum','size']);gp=(g['sum']+20*glob)/(g['size']+20);sku=t.groupby(['sku_id','group']).zero.agg(['sum','size']).reset_index();sku['probability']=(sku['sum']+15*sku['group'].map(gp))/(sku['size']+15);prior=test[['sku_id']].merge(sku[['sku_id','probability']],on='sku_id',how='left',validate='many_to_one').probability.fillna(glob).to_numpy();pz=(cp+prior)/2
positive=y>0;multi=CatBoostRegressor(**common,iterations=650,depth=4,learning_rate=.035,l2_leaf_reg=20,loss_function='MultiQuantile:alpha=0.1,0.25,0.5,0.75');multi.fit(a.iloc[:n].loc[positive,rich],y[positive]-ref[:n][positive],cat_features=cat);q=np.sort(np.maximum(0,save_predict(multi,'positive_quantiles.cbm',a.iloc[n:][rich])+ref[n:,None]),axis=1);alpha=np.array([0,.1,.25,.5,.75]);level=np.clip((.5-pz)/(1-pz),0,.5);hurdle=np.array([np.interp(l,alpha,np.r_[0,row]) for l,row in zip(level,q)])
production=np.log1p(predict_saved_model(a.iloc[n:],p/'models'));prev=pd.read_csv(p/'reports/history_refinement/candidate_forecast.csv');assert prev[['outlet_id','sku_id']].equals(test[['outlet_id','sku_id']]);best=np.log1p(prev.units_per_month.to_numpy());pet=a.iloc[n:]['group'].eq('Корма для животных').to_numpy();lp=np.where(pet,.5*production+.25*transfer+.25*hurdle,best)
res=test.copy();res['units_per_month']=np.expm1(lp);assert np.isfinite(res.units_per_month).all() and res.units_per_month.ge(0).all() and len(res)==4000;res.to_csv(d/'candidate_forecast.csv',index=False,float_format='%.12g');res['previous_candidate']=np.expm1(best);res['production']=np.expm1(production);res['transfer_component']=np.expm1(transfer);res['hurdle_component']=np.expm1(hurdle);res['pet']=pet;res.to_csv(d/'candidate_forecast_comparison.csv',index=False,float_format='%.12g')
metadata={'status':'experimental; submission and site unchanged','pet_combination':'0.5 * production_log + 0.25 * transfer_log + 0.25 * hurdle_log','other_groups':'unchanged previous history_refinement candidate',
 'base_columns':base,'rich_columns':rich,'categorical_columns':cat,'zero_global_prior':float(glob),'zero_sku_priors':sku[['sku_id','probability']].set_index('sku_id').probability.to_dict(),
 'original_log_mae':.4977346024367249,'alternate_log_mae':.4977224591410043,'model_reload_checks':checks,'full_inference_features_match_oof':True,'forecast_rows':len(res),'seconds':round(time.perf_counter()-start,2),
 'note':'Historical auxiliary training excluded held validation outlets in CV; final models use all available past auxiliary data. No test future targets are available or used.',
 'production_sha256':{name:hashlib.sha256((p/'submission'/name).read_bytes()).hexdigest() for name in ['forecast.csv','categories.csv','plan.csv','method.md']}}
(modeldir/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:metadata[k] for k in ['status','model_reload_checks','full_inference_features_match_oof','forecast_rows','seconds']},ensure_ascii=False))
