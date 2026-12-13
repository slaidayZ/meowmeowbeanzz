from pathlib import Path
import sys,json,time,hashlib
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from domain_research_inputs import require_domain_inputs
require_domain_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from historical_item_graph import HistoricalItemGraph,historical_targets,graph_to_dict,graph_from_dict
start=time.perf_counter();o=p/'reports/domain_adaptation/reproduction';o.mkdir(parents=True,exist_ok=True);d=p/'reports/domain_adaptation';d.mkdir(parents=True,exist_ok=True);models=d/'candidate_models';models.mkdir(exist_ok=True)
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv');test=pd.read_csv(p/'data/raw/test_pairs.csv');pairs=pd.concat([v[['outlet_id','sku_id']],test[['outlet_id','sku_id']]],ignore_index=True);assert not pairs.duplicated().any();pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(pairs));assert (pos>=0).all();a=f.iloc[pos].reset_index(drop=True);cats=[c for c in IMPROVED_COLUMNS if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cats);h=historical_targets(pd.read_csv(p/'data/processed/shipments_clean.csv'),pd.read_csv(p/'data/raw/skus.csv'),f,'2026-11-29')
with threadpool_limits(limits=4):
 graph=HistoricalItemGraph().fit(f,h);g=graph.predict(a);data=graph_to_dict(graph);(models/'item_graph.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');loaded=graph_from_dict(json.loads((models/'item_graph.json').read_text()));pd.testing.assert_frame_equal(g,loaded.predict(a),check_exact=True)
 x=a[IMPROVED_COLUMNS].copy()
 for c in g.columns[2:]:x[c]=g[c]
 offset=g.graph_log_reference.to_numpy();n=len(v);y=np.log1p(v.actual.to_numpy());params=dict(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False);m=CatBoostRegressor(**params);m.fit(x.iloc[:n],y-offset[:n],cat_features=cats);m.save_model(str(models/'graph_offset.cbm'));m2=CatBoostRegressor();m2.load_model(str(models/'graph_offset.cbm'));direct=m.predict(x.iloc[n:]);np.testing.assert_allclose(direct,m2.predict(x.iloc[n:]),rtol=1e-12,atol=1e-12);new=np.maximum(0,direct+offset[n:])
 previous=pd.read_csv(p/'reports/pet_refinement/candidate_forecast.csv');assert previous[['outlet_id','sku_id']].equals(test[['outlet_id','sku_id']]);old=np.log1p(previous.units_per_month.to_numpy());pet=a.iloc[n:]['group'].eq('Корма для животных').to_numpy();lp=np.where(pet,old,(old+new)/2)
res=test.copy();res['units_per_month']=np.expm1(lp);assert np.isfinite(res.units_per_month).all() and res.units_per_month.ge(0).all() and len(res)==4000;np.testing.assert_allclose(res.loc[pet,'units_per_month'],previous.loc[pet,'units_per_month'],rtol=1e-12,atol=1e-12);res.to_csv(d/'candidate_forecast.csv',index=False,float_format='%.12g');res['previous_candidate']=previous.units_per_month;res['graph_component']=np.expm1(new);res['pet_preserved']=pet;res.to_csv(d/'candidate_forecast_comparison.csv',index=False,float_format='%.12g')
metadata={'status':'experimental; production submission/plan/site unchanged','selection':'primary original OOF among fixed pet-preserving graph variants; alternate robustness on the same labels','combination':'pets: previous pet_refinement prediction unchanged; all other groups: equal mean of previous and new nonnegative log predictions',
 'feature_columns':list(x.columns),'categorical_columns':cats,'parameters':params,'graph_ridge':graph.ridge,'graph_irls_steps':graph.steps,'historical_donor_pairs':len(h),'historical_sku_count':len(graph.models),
 'source_target':'log1p(monthly monetary-equivalent historical rate), observed historical pair >=2 positive shipments; no absent pair given a zero target','prediction_mode':'log1p target minus graph_log_reference; add reference and clip before blending','original_log_mae':.4902576945693418,'alternate_log_mae':.4897333658255553,'saved_graph_reload_exact':True,'saved_catboost_predictions_match':True,'test_pairs':4000,'pet_forecasts_preserved':True,'seconds':round(time.perf_counter()-start,2),
 'production_sha256':{name:hashlib.sha256((p/'submission'/name).read_bytes()).hexdigest() for name in ['forecast.csv','categories.csv','plan.csv','method.md']}}
(models/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:metadata[k] for k in ['test_pairs','historical_donor_pairs','saved_graph_reload_exact','saved_catboost_predictions_match','pet_forecasts_preserved','seconds']},ensure_ascii=False))
