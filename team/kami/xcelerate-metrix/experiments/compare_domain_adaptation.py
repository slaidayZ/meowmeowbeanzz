from pathlib import Path
import sys,json,argparse,time
import numpy as np,pandas as pd
from catboost import CatBoostRegressor,CatBoostClassifier
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str((p/'src').resolve()))
from domain_research_inputs import require_domain_inputs
require_domain_inputs(p)
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.features import make_validation_index
from historical_item_graph import HistoricalItemGraph,historical_targets
parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['original','alternate'],default='original');parser.add_argument('--models',nargs='*');args=parser.parse_args();o=p/'reports/domain_adaptation/reproduction';o.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
f=pd.read_csv(p/'data/features/pair_features.csv.gz');v=pd.read_csv(p/'reports/models/validation_predictions.csv');ix=pd.MultiIndex.from_frame(f[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(v[['outlet_id','sku_id']]));a=f.iloc[ix].reset_index(drop=True)
pf=pd.read_csv(p/'reports/pet_refinement/pet_features.csv');a=a.merge(pf,on=['outlet_id','sku_id'],validate='one_to_one');base=IMPROVED_COLUMNS+list(pf.columns[2:]);cat=[c for c in base if a[c].dtype=='object'];a=prepare_frame(a,list(a.columns),cat)
h=pd.read_csv(p/'reports/pet_refinement/historical_launch_features.csv.gz');h=prepare_frame(h,list(h.columns),cat);hy=np.log1p(h.historical_target.to_numpy());href=h.peer_money_log_reference.to_numpy();historical=historical_targets(pd.read_csv(p/'data/processed/shipments_clean.csv'),pd.read_csv(p/'data/raw/skus.csv'),f,'2026-11-29')
y=np.log1p(v.actual.to_numpy());ref=a.peer_money_log_reference.to_numpy();folds=make_validation_index(v[['outlet_id','sku_id']],42 if args.split=='original' else 137,5).fold.to_numpy();assert v.assign(k=folds).groupby('outlet_id').k.nunique().eq(1).all();previous=pd.read_csv(p/f'reports/pet_refinement/{args.split}_final_predictions.csv');bm=np.log1p(v[['outlet_id','sku_id']].merge(previous[['outlet_id','sku_id','balanced_pet_candidate']],on=['outlet_id','sku_id'],validate='one_to_one').balanced_pet_candidate.to_numpy());v['benchmark']=np.expm1(bm);v['experiment_fold']=folds
params=dict(iterations=900,depth=5,learning_rate=.035,l2_leaf_reg=12,thread_count=4,loss_function='MAE',random_seed=42,allow_writing_files=False,verbose=False)
specs=['graph_feature','graph_offset','graph_huber','graph_shallow','graph_calibrated','label_shift','joint_shift'];specs=[x for x in specs if not args.models or x in args.models];results=[];audits=[];graphs={};graphlogs={}

def label_weights(train,allowed):
    # Smoothed P_target(Y-bin|group) / P_history(Y-bin|group), using TRAIN labels only.
    edges=np.array([-np.inf,0.,np.log1p(2),np.log1p(5),np.log1p(12),np.log1p(30),np.inf]);tb=np.searchsorted(edges,y[train],side='left')-1;hb=np.searchsorted(edges,hy[allowed],side='left')-1;tb=np.clip(tb,0,5);hb=np.clip(hb,0,5);w=np.ones(allowed.sum());hg=h.loc[allowed,'group'].to_numpy();tg=a.loc[train,'group'].to_numpy()
    for group in a.group.unique():
        mt=tg==group;mh=hg==group;pt=(np.bincount(tb[mt],minlength=6)+3)/(mt.sum()+18);ph=(np.bincount(hb[mh],minlength=6)+3)/(mh.sum()+18);w[mh]=np.clip(pt[hb[mh]]/ph[hb[mh]],.05,8.)
    return w/w.mean()

with threadpool_limits(limits=4):
 for name in specs:
  pred=np.zeros(len(v))
  for fold in range(5):
   held=folds==fold;train=~held;ho=v.loc[held,'outlet_id'].unique();allowed=~h.outlet_id.isin(ho).to_numpy();assert not set(h.loc[allowed,'outlet_id'])&set(ho)
   if name.startswith('graph'):
    if fold not in graphlogs:
     graph=HistoricalItemGraph().fit(f,historical,excluded_outlets=ho);gr=graph.predict(a);graphlogs[fold]=gr;graphs[fold]=graph
    gr=graphlogs[fold];x=a[IMPROVED_COLUMNS].copy()
    for c in gr.columns[2:]:x[c]=gr[c]
    graphref=gr.graph_log_reference.to_numpy();offset=graphref if name in ['graph_offset','graph_huber','graph_shallow','graph_calibrated'] else ref
    if name=='graph_calibrated':
     # Shrunk SKU residual shifts, fitted to the historical-only graph predictions.
     res=y[train]-graphref[train];globalshift=float(np.median(res));group_shift={g:float(np.median(res[a.loc[train,'group'].eq(g)])) for g in a.group.unique()};t=pd.DataFrame({'sku':a.loc[train,'sku_id'],'group':a.loc[train,'group'],'res':res});med=t.groupby('sku').res.median();count=t.groupby('sku').size();shift=np.array([(count.get(sku,0)*med.get(sku,globalshift)+20*group_shift[group])/(count.get(sku,0)+20) for sku,group in a.loc[held,['sku_id','group']].itertuples(index=False,name=None)]);pred[held]=np.maximum(0,graphref[held]+shift)
    else:
     over={'loss_function':'Huber:delta=0.5'} if name=='graph_huber' else {'depth':3,'l2_leaf_reg':20} if name=='graph_shallow' else {};m=CatBoostRegressor(**{**params,**over});m.fit(x.loc[train],y[train]-offset[train],cat_features=cat);pred[held]=np.maximum(0,m.predict(x.loc[held])+offset[held])
    history_count=int((~historical.outlet_id.isin(ho)).sum());info={}
   else:
    lw=label_weights(train,allowed);weights=lw.copy();info={'label_weight_min':float(lw.min()),'label_weight_max':float(lw.max())}
    if name=='joint_shift':
     invariant=['sku_id','type','district','locality','group','area_m2','checkouts','is_key_account','price_kzt','weight_kg','min_pack','product_family','product_animal','product_form','product_premium','group_affinity_median','group_affinity_mean','point_affinity_median','animal_affinity_median','form_affinity_median','collaborative_affinity','group_profile_support']
     xx=pd.concat([a.loc[train,invariant],h.loc[allowed,invariant]],ignore_index=True);domain=CatBoostClassifier(iterations=350,depth=3,learning_rate=.035,l2_leaf_reg=20,thread_count=4,loss_function='Logloss',random_seed=42,allow_writing_files=False,verbose=False);domain.fit(xx,np.r_[np.ones(train.sum()),np.zeros(allowed.sum())],cat_features=[c for c in invariant if c in cat]);pr=domain.predict_proba(h.loc[allowed,invariant])[:,1];ratio=np.clip(pr/np.maximum(1-pr,1e-4)*allowed.sum()/train.sum(),.1,5.);weights*=ratio;weights/=weights.mean();info['covariate_weight_min']=float(ratio.min());info['covariate_weight_max']=float(ratio.max())
    xx=pd.concat([a.loc[train,base],h.loc[allowed,base]],ignore_index=True);target=np.r_[y[train]-ref[train],hy[allowed]-href[allowed]];w=np.r_[np.ones(train.sum()),.15*weights];m=CatBoostRegressor(**params);m.fit(xx,target,cat_features=cat,sample_weight=w);pred[held]=np.maximum(0,m.predict(a.loc[held,base])+ref[held]);history_count=int(allowed.sum())
   audits.append({'method':name,'fold':fold,'historical_train_pairs':history_count,'held_outlet_overlap':0,**info});print(args.split,name,fold+1,'seconds',round(time.perf_counter()-start,1),flush=True)
  for method,lp in [(name,pred),('blend_'+name,.5*pred+.5*bm)]:
   row={'name':method,'log_mae':float(np.abs(lp-y).mean()),'groups':{g:float(np.abs(lp[v.group.eq(g)]-y[v.group.eq(g)]).mean()) for g in v.group.unique()}};results.append(row);v[method]=np.expm1(lp);print(json.dumps(row,ensure_ascii=False),flush=True)
  suffix='_'.join(args.models) if args.models else 'all';v.to_csv(o/f'{args.split}_{suffix}_predictions.csv',index=False);(o/f'{args.split}_{suffix}_results.json').write_text(json.dumps({'results':results,'params':params,'audit':audits,'history_graph_pairs':len(historical),'base_columns':base,'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2))
