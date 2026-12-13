"""Other model families, fixed grouped folds and settings, no outer early stopping."""
from pathlib import Path
import sys,json,time,argparse,warnings
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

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
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from metrix.training import IMPROVED_COLUMNS
from metrix.features import make_validation_index
from metrix.evaluation import regression_metrics
import sklearn,lightgbm,xgboost
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');parser.add_argument('--models',nargs='*');args=parser.parse_args()
p=ROOT;out=ROOT/'reports/model_zoo/reproduction';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv')
metadata=json.loads((p/'models/selected_model.json').read_text());wide=metadata['feature_columns'];base=IMPROVED_COLUMNS
positions=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]))
a=f.iloc[positions].reset_index(drop=True)
cat=[c for c in wide if a[c].dtype=='object']
for c in cat:a[c]=a[c].fillna('unknown').astype('category')
folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy()
assert v.assign(f=folds).groupby('outlet_id').f.nunique().eq(1).all()
if args.split=='original':benchmark=v.prediction.to_numpy()
else:
 q=pd.read_csv(p/'reports/focus_groups/experiment_predictions.csv',usecols=['outlet_id','sku_id','alternate_base_item_huber'])
 benchmark=v[['outlet_id','sku_id']].merge(q,on=['outlet_id','sku_id'],validate='one_to_one').alternate_base_item_huber.to_numpy()
y=np.log1p(v.actual.to_numpy());reference=a.peer_money_log_reference.to_numpy();results=[];v['benchmark']=benchmark;v['experiment_fold']=folds
LGB_PARAMS=dict(n_estimators=700,learning_rate=.035,num_leaves=15,max_depth=5,min_child_samples=35,reg_lambda=10.,objective='regression_l1',cat_smooth=15.,min_data_per_group=15,deterministic=True,force_col_wise=True,verbosity=-1,n_jobs=4,random_state=42)
XGB_PARAMS=dict(n_estimators=700,learning_rate=.035,max_depth=4,min_child_weight=12.,reg_lambda=10.,subsample=1.,colsample_bytree=.9,objective='reg:absoluteerror',tree_method='hist',enable_categorical=True,n_jobs=4,random_state=42,verbosity=0)
HIST_PARAMS=dict(loss='absolute_error',learning_rate=.04,max_iter=600,max_leaf_nodes=15,max_depth=5,min_samples_leaf=25,l2_regularization=10.,categorical_features='from_dtype',early_stopping=False,random_state=42)
EXTRA_PARAMS=dict(n_estimators=120,criterion='absolute_error',min_samples_leaf=10,min_samples_split=20,max_features=.75,n_jobs=4,random_state=42)
settings=[('lightgbm_base','lightgbm',base,LGB_PARAMS),('lightgbm_wide','lightgbm',wide,LGB_PARAMS),('xgboost_wide','xgboost',wide,XGB_PARAMS),('hist_gradient','hist',wide,HIST_PARAMS),('extra_trees','extra',base,EXTRA_PARAMS)]
if args.models:settings=[s for s in settings if s[0] in args.models]
for name,engine,columns,params in settings:
 predicted=np.zeros(len(v));X=a[columns].copy();cats=[c for c in columns if c in cat]
 try:
  with threadpool_limits(limits=4):
   for fold in range(5):
    held=folds==fold
    if engine=='lightgbm':model=LGBMRegressor(**params)
    elif engine=='xgboost':model=XGBRegressor(**params)
    elif engine=='hist':model=HistGradientBoostingRegressor(**params)
    else:
     numerical=[c for c in columns if c not in cats]
     transform=ColumnTransformer([('numeric',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),numerical),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
     model=make_pipeline(transform,ExtraTreesRegressor(**params))
    with warnings.catch_warnings():
     warnings.simplefilter('ignore',UserWarning)
     model.fit(X.loc[~held],y[~held]-reference[~held])
     predicted[held]=np.maximum(0,np.expm1(model.predict(X.loc[held])+reference[held]))
    print(args.split,name,'fold',fold+1,'done',flush=True)
  v[name]=predicted
  for method,pred in [(name,predicted),('blend_'+name,np.expm1(.5*np.log1p(benchmark)+.5*np.log1p(predicted)))]:
   v[method]=pred
   row={'split':args.split,'method':method,'engine':engine,'features':columns,'parameters':params,'overall':regression_metrics(v.actual,pred),
        'groups':{g:regression_metrics(v.actual[v.group.eq(g)],pred[v.group.eq(g)]) for g in v.group.unique()},
        'fold_errors':[regression_metrics(v.actual[folds==k],pred[folds==k])['log_mae'] for k in range(5)]}
   results.append(row);print(method,round(row['overall']['log_mae'],6),{g:round(m['log_mae'],6) for g,m in row['groups'].items()},flush=True)
 except Exception as error:
  results.append({'split':args.split,'method':name,'error':type(error).__name__+': '+str(error)})
  print(name,'failed',type(error).__name__,str(error)[:800],flush=True)
 (out/(args.split+'_results.json')).write_text(json.dumps({'versions':{'sklearn':sklearn.__version__,'lightgbm':lightgbm.__version__,'xgboost':xgboost.__version__},'results':results},ensure_ascii=False,indent=2))
 v.to_csv(out/(args.split+'_predictions.csv'),index=False)
print('total seconds',time.perf_counter()-start,flush=True)
