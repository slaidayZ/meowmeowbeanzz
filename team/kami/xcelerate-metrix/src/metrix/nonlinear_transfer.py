"""Per-SKU nonlinear source task learned only from permitted historical documents."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
from metrix.training import prepare_frame


class NonlinearItemTransfer:
    def __init__(self,seed=42):self.seed=seed;self.models={};self.specs={}

    def fit(self,features,historical):
        with threadpool_limits(limits=4):
            for sku,q in historical.groupby('sku_id',sort=True):
                numeric=[c for c in features if c.startswith(('item_affinity_','item_money_log_')) and not c.endswith('_'+sku)]+['area_m2','checkouts','history_exposure_days','point_other_n_skus','target_group_other_n_skus','group_affinity_median','point_affinity_median']
                cats=['type','district','locality'];cols=numeric+cats;positions=q.feature_position.to_numpy();source=prepare_frame(features.iloc[positions],cols,cats)
                target=q.log_target.to_numpy()-features.iloc[positions].peer_money_log_reference.to_numpy()
                params=dict(iterations=350,depth=3,learning_rate=.05,l2_leaf_reg=20,thread_count=4,loss_function='MAE',random_seed=self.seed,allow_writing_files=False,verbose=False)
                model=CatBoostRegressor(**params);model.fit(source,target,cat_features=cats);res=target-model.predict(source)
                self.models[sku]=model;self.specs[sku]={'columns':cols,'categorical':cats,'params':params,'donors':len(q),'residual_mad':float(np.median(abs(res-np.median(res))))}
        return self

    def predict(self,features):
        out=features[['outlet_id','sku_id']].copy()
        for c in ['nonlinear_log_reference','nonlinear_residual_mad','nonlinear_donors','nonlinear_support']:out[c]=np.nan
        for sku,positions in features.groupby('sku_id',sort=False).indices.items():
            s=self.specs[sku];f=features.iloc[positions];raw=self.models[sku].predict(prepare_frame(f,s['columns'],s['categorical']))+f.peer_money_log_reference.to_numpy()
            out.iloc[positions,out.columns.get_loc('nonlinear_log_reference')]=np.maximum(0,raw)
            out.iloc[positions,out.columns.get_loc('nonlinear_residual_mad')]=s['residual_mad'];out.iloc[positions,out.columns.get_loc('nonlinear_donors')]=s['donors']
            cols=[c for c in s['columns'] if c.startswith('item_affinity_')]
            out.iloc[positions,out.columns.get_loc('nonlinear_support')]=f[cols].notna().sum(axis=1).to_numpy()
        return out

    def save(self,directory):
        directory.mkdir(parents=True,exist_ok=True)
        for sku,model in self.models.items():model.save_model(str(directory/(sku+'.cbm')))
        metadata={'seed':self.seed,'specs':self.specs,'source':'all permitted historical observed pairs; no future placement answers','unobserved_pairs_not_labelled_zero':True}
        (directory/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')

    @classmethod
    def load(cls,directory):
        meta=json.loads((directory/'metadata.json').read_text());obj=cls(meta['seed']);obj.specs=meta['specs']
        for sku in obj.specs:
            model=CatBoostRegressor();model.load_model(str(directory/(sku+'.cbm')));obj.models[sku]=model
        return obj


def load_nonlinear_source(config,features,historical,validation):
    # The source task may use all known past data, as do unsupervised historical factors.
    # The future focal pair is absent from this source; only its other-item history is known.
    keys=pd.MultiIndex.from_frame(validation[['outlet_id','sku_id']])
    if keys.isin(pd.MultiIndex.from_frame(historical[['outlet_id','sku_id']])).any():raise ValueError('Будущая проверочная пара попала в исторический источник.')
    root=config['paths']['features_dir']/'nonlinear_source';manifest=root/'cache.json';digest=hashlib.sha256()
    for path in [config['paths']['features_dir']/'pair_features.csv.gz',config['paths']['processed_dir']/'shipments_clean.csv',Path(__file__)]:digest.update(path.read_bytes())
    digest.update(str(config['seed']).encode());fingerprint=digest.hexdigest()
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if m.get('fingerprint')==fingerprint and all((root/name).exists() and hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in m.get('files',{}).items()) and len(m.get('files',{}))==41:
            return NonlinearItemTransfer.load(root)
    obj=NonlinearItemTransfer(config['seed']).fit(features,historical);obj.save(root)
    manifest.write_text(json.dumps({'fingerprint':fingerprint,'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.iterdir() if f.name!='cache.json'}},indent=2)+'\n')
    print('Нелинейный перенос: обучены 40 исторических моделей, будущие ответы не использованы.',flush=True)
    return obj
