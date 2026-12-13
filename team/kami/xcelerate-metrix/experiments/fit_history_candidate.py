from pathlib import Path
import sys,json,time,hashlib
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'src'))
# macOS wheels use OpenMP; expose only the trusted sklearn wheel's bundled runtime to this child process.
import os, importlib.util
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
if sys.platform == "darwin" and not os.environ.get("METRIX_MODEL_ZOO_CHILD"):
    spec = importlib.util.find_spec("sklearn")
    if spec is None: raise RuntimeError("Install experiments/requirements-model-zoo.txt in a separate environment first")
    omp = Path(spec.origin).parent / ".dylibs"
    if omp.is_dir():
        env = {**os.environ, "DYLD_LIBRARY_PATH": str(omp), "METRIX_MODEL_ZOO_CHILD": "1"}
        os.execve(sys.executable, [sys.executable, *sys.argv], env)

import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits
from metrix.training import IMPROVED_COLUMNS,prepare_frame,predict_saved_model
from history_refinement_features import build_history_refinement
from factor_view_features import build_factor_views
start=time.perf_counter();o=p/'reports/history_refinement';dest=p/'reports/history_refinement';dest.mkdir(parents=True,exist_ok=True);models=dest/'candidate_models';models.mkdir(exist_ok=True)
v=pd.read_csv(p/'reports/models/validation_predictions.csv');test=pd.read_csv(p/'data/raw/test_pairs.csv');pairs=pd.concat([v[['outlet_id','sku_id']],test[['outlet_id','sku_id']]],ignore_index=True)
assert not pairs.duplicated().any();ship=pd.read_csv(p/'data/processed/shipments_clean.csv');raw=pd.read_csv(p/'data/raw/shipments.csv',usecols=['outlet_id','sku_id'])
rawkeys=pd.MultiIndex.from_frame(raw);validkeys=pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]);assert not validkeys.isin(rawkeys).any()
assert not set(v.outlet_id)&set(test.outlet_id)
f=pd.read_csv(p/'data/features/pair_features.csv.gz');idx=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(pairs));assert (idx>=0).all();a=f.iloc[idx].reset_index(drop=True)
outlets=pd.read_csv(p/'data/raw/outlets.csv');skus=pd.read_csv(p/'data/raw/skus.csv')
hr=build_history_refinement(outlets,skus,ship,pairs,'2026-11-29');fv=build_factor_views(outlets,skus,ship,pairs,'2026-11-29')
# Validate batched inference features against the exact research matrices.
for got,file in [(hr,'extra.csv'),(fv,'factor_features.csv')]:
 expected=pd.read_csv(o/file);pd.testing.assert_frame_equal(got.iloc[:len(v)].reset_index(drop=True),expected,check_dtype=False,atol=1e-10,rtol=1e-10)
a=a.merge(hr,on=['outlet_id','sku_id'],validate='one_to_one').merge(fv,on=['outlet_id','sku_id'],validate='one_to_one')
basecols=json.loads((p/'models/selected_model.json').read_text())['feature_columns'];cols=IMPROVED_COLUMNS+list(hr.columns[2:])+list(fv.columns[2:]);cats=[c for c in cols if a[c].dtype=='object'];X=prepare_frame(a,cols,cats);y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();n=len(v)
params=json.loads((o/'original_combined_history_results.json').read_text())['params'];m=CatBoostRegressor(**params);m.fit(X.iloc[:n],y-ref[:n],cat_features=cats);m.save_model(str(models/'history.cbm'));hp=np.maximum(0,m.predict(X.iloc[n:])+ref[n:])
# Ensure saved research model and direct inference agree.
m2=CatBoostRegressor();m2.load_model(str(models/'history.cbm'));assert np.allclose(m.predict(X.iloc[n:]),m2.predict(X.iloc[n:]),rtol=1e-12,atol=1e-12)
xparams=dict(n_estimators=700,learning_rate=.035,max_depth=4,min_child_weight=12.,reg_lambda=10.,subsample=1.,colsample_bytree=.9,objective='reg:absoluteerror',tree_method='hist',enable_categorical=True,n_jobs=4,random_state=42,verbosity=0)
xx=a[basecols].copy();xcats=[c for c in basecols if xx[c].dtype=='object']
for c in xcats:xx[c]=xx[c].fillna('unknown').astype('category')
with threadpool_limits(limits=4):
 xm=XGBRegressor(**xparams);xm.fit(xx.iloc[:n],y-ref[:n]);xp=np.maximum(0,xm.predict(xx.iloc[n:])+ref[n:]);xm.save_model(models/'xgboost.ubj')
 xm2=XGBRegressor();xm2.load_model(models/'xgboost.ubj');assert np.allclose(xm.predict(xx.iloc[n:]),xm2.predict(xx.iloc[n:]),rtol=1e-12,atol=1e-12)
bp=np.log1p(predict_saved_model(a.iloc[n:],p/'models'));pred=np.expm1((bp+hp+xp)/3)
assert np.isfinite(pred).all() and (pred>=0).all() and len(pred)==4000
res=test.copy();res['units_per_month']=pred;res.to_csv(dest/'candidate_forecast.csv',index=False,float_format='%.12g')
res['production_units_per_month']=np.expm1(bp);res['history_units_per_month']=np.expm1(hp);res['xgboost_units_per_month']=np.expm1(xp);res.to_csv(dest/'candidate_forecast_comparison.csv',index=False,float_format='%.12g')
metadata={'status':'experimental; not used for final categories/plan/site','combination':'equal mean of 3 clipped log1p predictions: saved production ensemble, new history CatBoost, XGBoost',
 'history_feature_columns':cols,'history_categorical_columns':cats,'history_parameters':params,'xgboost_feature_columns':basecols,'xgboost_parameters':xparams,
 'target':'log1p(units_per_month) minus peer_money_log_reference; add reference and clip each view to >=0 before averaging',
 'original_oof_log_mae':.4981770801732416,'alternate_oof_log_mae':.49985843327727036,'test_pairs':4000,'saved_model_inference_matches':True,
 'validation_and_test_outlets_disjoint':True,'validation_focal_history_absent':True,'features_match_cross_validation':True,'seconds':round(time.perf_counter()-start,3),
 'production_sha256':{name:hashlib.sha256((p/'submission'/name).read_bytes()).hexdigest() for name in ['forecast.csv','categories.csv','plan.csv','method.md']}}
(models/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:metadata[k] for k in ['status','test_pairs','saved_model_inference_matches','features_match_cross_validation','seconds']},ensure_ascii=False))
