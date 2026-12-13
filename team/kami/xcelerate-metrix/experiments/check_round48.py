"""Reproduce the selected nonlinear residual experiment against a frozen backbone."""
from pathlib import Path
import sys,argparse,json,time,hashlib
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'src'))
from metrix.config import load_config
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
from metrix.item_graph import historical_targets
from metrix.nonlinear_transfer import load_nonlinear_source
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');args=parser.parse_args()
for name,digest in json.loads((p/'reports/round48/input_fingerprint.json').read_text()).items():
 if hashlib.sha256((p/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Frozen experiment input changed: {name}')
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'data/raw/val_pairs.csv');v['actual']=v.units_per_month;pos=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[pos].reset_index(drop=True);cat=[c for c in IMPROVED_COLUMNS if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat)
h=historical_targets(pd.read_csv(p/'data/processed/shipments_clean.csv'),pd.read_csv(p/'data/raw/skus.csv'),f,'2026-11-29');source=load_nonlinear_source(load_config(p/'config.json'),f,h,v);gr=source.predict(a);x=a[IMPROVED_COLUMNS].copy()
for c in gr.columns[2:]:x[c]=gr[c].to_numpy()
offset=gr.nonlinear_log_reference.to_numpy();y=np.log1p(v.actual.to_numpy());folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();raw=np.zeros(len(v))
for fold in range(5):
 held=folds==fold;m=CatBoostRegressor(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False);m.fit(x.loc[~held],y[~held]-offset[~held],cat_features=cat);raw[held]=np.maximum(0,m.predict(x.loc[held])+offset[held])
frozen=pd.read_csv(p/'reports/round48'/('original_all_predictions.csv' if args.split=='original' else 'alternate_smooth_rich_graph_low_ridge_graph_predictions.csv'));old=np.log1p(v[['outlet_id','sku_id']].merge(frozen[['outlet_id','sku_id','benchmark']],on=['outlet_id','sku_id'],validate='one_to_one').benchmark.to_numpy());pred=np.where(a.group.eq('Корма для животных'),old,(old+raw)/2);v['prediction']=np.expm1(pred);out=p/'reports/round48/reproduction';out.mkdir(exist_ok=True);v.to_csv(out/(args.split+'_predictions.csv'),index=False);print(json.dumps({'split':args.split,'log_mae':float(abs(pred-y).mean())}))
