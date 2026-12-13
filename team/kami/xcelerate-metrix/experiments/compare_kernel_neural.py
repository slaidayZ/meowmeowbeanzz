from pathlib import Path
import sys,json,time,warnings
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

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
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from metrix.training import IMPROVED_COLUMNS
from metrix.features import make_validation_index
from metrix.evaluation import regression_metrics
p=ROOT;out=ROOT/'reports/model_zoo/reproduction';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv')
pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]))
X=f.iloc[pos][IMPROVED_COLUMNS].reset_index(drop=True).copy();cats=[c for c in X if X[c].dtype=='object'];numeric=[c for c in X if c not in cats]
for c in cats:X[c]=X[c].fillna('unknown').astype(str)
# Fixed monotonic transformation; all learned imputation/scaling/encoding stays inside the training fold.
X[numeric]=np.sign(X[numeric])*np.log1p(np.abs(X[numeric]))
y=np.log1p(v.actual.to_numpy());ref=f.iloc[pos].peer_money_log_reference.to_numpy();results=[]
for name,settings in [('svr',dict(C=2.,epsilon=.05,gamma='scale',kernel='rbf')),('mlp',dict(hidden_layer_sizes=(48,24),alpha=3.,learning_rate_init=.002,max_iter=500,early_stopping=True,validation_fraction=.15,n_iter_no_change=35,tol=1e-4,random_state=42))]:
 pred=np.zeros(len(v));folds=v.fold.to_numpy()
 with threadpool_limits(limits=4):
  for fold in range(5):
   held=folds==fold
   prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),RobustScaler()),numeric),('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
   model=make_pipeline(prep,SVR(**settings) if name=='svr' else MLPRegressor(**settings))
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');model.fit(X.loc[~held],y[~held]-ref[~held]);pred[held]=np.maximum(0,np.expm1(model.predict(X.loc[held])+ref[held]))
   print(name,fold+1,'done',flush=True)
 for method,prediction in [(name,pred),('blend_'+name,np.expm1(.5*np.log1p(v.prediction)+.5*np.log1p(pred)))]:
  v[method]=prediction;r={'method':method,'parameters':settings,'overall':regression_metrics(v.actual,prediction),'groups':{g:regression_metrics(v.actual[v.group.eq(g)],prediction[v.group.eq(g)]) for g in v.group.unique()}}
  results.append(r);print(method,r['overall']['log_mae'],{g:round(d['log_mae'],6) for g,d in r['groups'].items()},flush=True)
 (out/'kernel_neural_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));v.to_csv(out/'kernel_neural_predictions.csv',index=False)
print('seconds',time.perf_counter()-start)
