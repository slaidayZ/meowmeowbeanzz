"""Per-item robust masked historical regression, not a factorisation or future-label graph."""
import numpy as np
import pandas as pd
from scipy.linalg import solve


class HistoricalItemGraph:
    def __init__(self, ridge=20., steps=8):
        self.ridge=ridge;self.steps=steps
    def fit(self, features, history, excluded_outlets=()):
        self.models={};self.skus=sorted(features.sku_id.unique());cat=sorted(features.type.unique());self.types=cat
        allowed=~history.outlet_id.isin(excluded_outlets)
        for sku,q in history.loc[allowed].groupby('sku_id',sort=True):
            ids=q.feature_position.to_numpy();frame=features.iloc[ids];X,columns=self.design(frame,sku);med=np.nanmedian(X,axis=0);med=np.nan_to_num(med);missing=~np.isfinite(X);z=np.where(missing,med,X);scale=np.maximum(np.nanstd(z,axis=0),.15);mean=z.mean(axis=0);z=(z-mean)/scale
            A=np.column_stack([np.ones(len(z)),z]);target=q.log_target.to_numpy()-frame.peer_money_log_reference.to_numpy();pen=np.full(A.shape[1],self.ridge);pen[0]=1.;w=np.ones(len(A));beta=np.zeros(A.shape[1])
            for _ in range(self.steps):
                beta=solve(A.T@(w[:,None]*A)+np.diag(pen),A.T@(w*target),assume_a='pos',check_finite=False);res=target-A@beta;w=1/np.sqrt(res**2+.2**2)
            self.models[sku]={'med':med,'mean':mean,'scale':scale,'beta':beta,'columns':columns,'donors':len(q),'residual_mad':float(np.median(np.abs(res-np.median(res))))}
        return self
    def design(self,frame,sku):
        # Unknown histories are median-imputed with an explicit observed mask; never labelled zero demand.
        cols=[f'item_affinity_{s}' for s in self.skus if s!=sku]
        values=frame[cols].to_numpy();mask=np.isfinite(values).astype(float)
        catalog=np.column_stack([np.log1p(frame.area_m2),np.log1p(frame.checkouts)])
        types=np.column_stack([frame.type.eq(t).to_numpy().astype(float) for t in self.types])
        return np.column_stack([values,mask,catalog,types]),cols+['observed_'+c for c in cols]+['log_area','log_checkouts']+['type_'+t for t in self.types]
    def predict(self,features):
        out=features[['outlet_id','sku_id']].copy();pred=np.zeros(len(features));mad=np.zeros(len(features));donors=np.zeros(len(features));support=np.zeros(len(features))
        for sku,positions in features.groupby('sku_id',sort=False).indices.items():
            if sku not in self.models:raise ValueError(f'No historical donors for {sku}')
            m=self.models[sku];X,columns=self.design(features.iloc[positions],sku);assert columns==m['columns'];z=(np.where(np.isfinite(X),X,m['med'])-m['mean'])/m['scale'];z=np.clip(z,-8,8);A=np.column_stack([np.ones(len(z)),z]);pred[positions]=np.maximum(0,A@m['beta']+features.iloc[positions].peer_money_log_reference.to_numpy());mad[positions]=m['residual_mad'];donors[positions]=m['donors'];support[positions]=np.isfinite(features.iloc[positions][[f'item_affinity_{s}' for s in self.skus if s!=sku]].to_numpy()).sum(axis=1)
        out['graph_log_reference']=pred;out['graph_residual_mad']=mad;out['graph_donors']=donors;out['graph_profile_support']=support
        return out


def historical_targets(shipments,skus,features,end):
    s=shipments.copy();s['date']=pd.to_datetime(s.date);end=pd.Timestamp(end)
    if s.date.gt(end).any():raise ValueError('Future shipment')
    first=s[s.doc_type.eq('отгрузка')&s.units.gt(0)].groupby(['outlet_id','sku_id']).agg(first=('date','min'),n=('date','size'))
    h=s.groupby(['outlet_id','sku_id']).amount_kzt.sum().to_frame().join(first).reset_index();h=h[h.n.ge(2)].merge(skus[['sku_id','price_kzt']],on='sku_id');h['log_target']=np.log1p(h.amount_kzt.clip(lower=0)/h.price_kzt*30/((end-h['first']).dt.days+1));h['feature_position']=pd.MultiIndex.from_frame(features[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(h[['outlet_id','sku_id']]));assert h.feature_position.ge(0).all();return h


def graph_to_dict(graph):
    return {'ridge':graph.ridge,'steps':graph.steps,'skus':graph.skus,'types':graph.types,'models':{sku:{key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in model.items()} for sku,model in graph.models.items()}}


def graph_from_dict(data):
    graph=HistoricalItemGraph(data['ridge'],data['steps']);graph.skus=data['skus'];graph.types=data['types'];graph.models={sku:{key:np.asarray(value,dtype=float) if key in ['med','mean','scale','beta'] else value for key,value in model.items()} for sku,model in data['models'].items()};return graph
