"""Selected, fully trainable group-routed ensemble. No cached test forecasts in inference."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,CatBoostClassifier
from threadpoolctl import threadpool_limits
from metrix.training import IMPROVED_COLUMNS,prepare_frame
from metrix.item_graph import HistoricalItemGraph,historical_targets,graph_to_dict,graph_from_dict
from metrix.launch_history import load_launch_history

METHOD='nonlinear_transfer_ensemble'
PET_GROUP='Корма для животных'
XGB_PARAMS=dict(n_estimators=700,learning_rate=.035,max_depth=4,min_child_weight=12.,reg_lambda=10.,subsample=1.,colsample_bytree=.9,objective='reg:absoluteerror',tree_method='hist',enable_categorical=True,n_jobs=4,random_state=42,verbosity=0)


def mix_logs(legacy,history,xgboost,graph,transfer,hurdle,is_pet):
    """All inputs are nonnegative log1p predictions; one fixed recipe per product group."""
    return np.where(is_pet,.5*legacy+.25*transfer+.25*hurdle,
                    .5*((legacy+history+xgboost)/3)+.5*graph)


def zero_priors(frame,target):
    t=frame[['sku_id','group']].copy();t['zero']=(np.asarray(target)==0).astype(float)
    global_prior=float((t.zero.sum()+1)/(len(t)+20));g=t.groupby('group').zero.agg(['sum','size']);gp=(g['sum']+20*global_prior)/(g['size']+20)
    sku=t.groupby(['sku_id','group']).zero.agg(['sum','size']).reset_index();sku['p']=(sku['sum']+15*sku['group'].map(gp))/(sku['size']+15)
    return global_prior,sku.set_index('sku_id').p.to_dict()


def mixture_median(quantiles,probability):
    q=np.sort(np.maximum(0,np.asarray(quantiles)),axis=1);p=np.asarray(probability)
    levels=np.clip((.5-p)/(1-p),0,.5)
    return np.array([np.interp(level,[0,.1,.25,.5,.75],np.r_[0,row]) for level,row in zip(levels,q)])


class BestContext:
    def __init__(self,config,features=None,validation=None):
        self.config=config;p=config['paths']
        self.features=pd.read_csv(p['features_dir']/'pair_features.csv.gz') if features is None else features
        self.validation=pd.read_csv(p['reports_dir']/'models/validation_predictions.csv') if validation is None else validation
        ix=pd.MultiIndex.from_frame(self.features[['outlet_id','sku_id']]).get_indexer(pd.MultiIndex.from_frame(self.validation[['outlet_id','sku_id']]))
        if (ix<0).any():raise ValueError('Не хватает признаков проверочных пар.')
        self.frame=self.features.iloc[ix].reset_index(drop=True)
        self.target=np.log1p(self.validation.actual.to_numpy())
        self.launches=load_launch_history(config)
        self.historical=historical_targets(pd.read_csv(p['processed_dir']/'shipments_clean.csv'),pd.read_csv(p['data_dir']/'skus.csv'),self.features,config['history_end'])
        from metrix.nonlinear_transfer import load_nonlinear_source
        self.nonlinear=load_nonlinear_source(config,self.features,self.historical,self.validation)
        self.skus=pd.read_csv(p['data_dir']/'skus.csv').sku_id.tolist()


class BestEnsemble:
    def __init__(self,context=None):
        self.context=context;self.models={};self.definitions={}
        if context is None:return
        f=context.features;self.base=IMPROVED_COLUMNS
        self.wide=self.base+[f'item_{kind}_{sku}' for kind in ['money_log','affinity'] for sku in context.skus]
        self.hr=[c for c in f if c.startswith('hr_')];self.fv=[c for c in f if c.startswith('fv_')];self.pf=[c for c in f if c.startswith('pf_')]
        if (len(self.hr),len(self.fv),len(self.pf))!=(33,6,20):raise ValueError('Выполните features: нужны 33+6+20 новых исторических признаков.')
        self.history_columns=self.base+self.hr+self.fv;self.pet_columns=self.base+self.pf;self.rich=self.history_columns+self.pf
        self.categorical=[c for c in self.base if f[c].dtype=='object'];self.input_columns=list(dict.fromkeys(self.wide+self.hr+self.fv+self.pf))
        self.parameters={**context.config['model'],'loss_function':'MAE','random_seed':context.config['seed'],'allow_writing_files':False,'verbose':False,'task_type':'CPU'}
        self.xgb_parameters={**XGB_PARAMS,'random_state':context.config['seed']}

    def _fit_cb(self,name,X,target,overrides=None,classifier=False):
        settings={**self.parameters,**(overrides or {})};cls=CatBoostClassifier if classifier else CatBoostRegressor
        model=cls(**settings);cats=[c for c in X if c in self.categorical]
        model.fit(prepare_frame(X,list(X.columns),cats),target,cat_features=cats)
        self.models[name]=model;self.definitions[name]={'engine':'catboost_classifier' if classifier else 'catboost','model_file':name+'.cbm','feature_columns':list(X.columns),'categorical_columns':cats,'parameters':settings}
        return model

    def _cb(self,name,frame,probability=False):
        definition=self.definitions[name];x=prepare_frame(frame,definition['feature_columns'],definition['categorical_columns'])
        return self.models[name].predict_proba(x)[:,1] if probability else self.models[name].predict(x)

    def _xgb_frame(self,frame):
        x=frame[self.wide].copy()
        for c in self.categorical:x[c]=pd.Categorical(x[c].fillna('unknown').astype(str),categories=self.category_values[c])
        return x

    def fit(self,train):
        from xgboost import XGBRegressor
        ctx=self.context;train=np.asarray(train,dtype=int);a=ctx.frame.iloc[train].copy();y=ctx.target[train];ref=a.peer_money_log_reference.to_numpy()
        missing=np.ones(len(ctx.frame),dtype=bool);missing[train]=False;excluded=ctx.validation.loc[missing,'outlet_id'].unique()
        if set(a.outlet_id)&set(excluded):raise ValueError('Точка одновременно попала в обучение и проверку.')
        self.category_values={c:sorted(ctx.features[c].fillna('unknown').astype(str).unique().tolist()) for c in self.categorical}
        with threadpool_limits(limits=4):
            self._fit_cb('legacy_mae',a[self.base],y-ref)
            self._fit_cb('legacy_items',a[self.wide],y-ref)
            self._fit_cb('legacy_huber',a[self.base],y-ref,{'loss_function':'Huber:delta=0.5'})
            self._fit_cb('history',a[self.history_columns],y-ref)
            xm=XGBRegressor(**self.xgb_parameters);xm.fit(self._xgb_frame(a),y-ref);self.models['xgboost']=xm
            self.definitions['xgboost']={'engine':'xgboost','model_file':'xgboost.ubj','feature_columns':self.wide,'categorical_columns':self.categorical,'parameters':self.xgb_parameters}
            self.graph=HistoricalItemGraph().fit(ctx.features,ctx.historical,excluded_outlets=excluded)
            gr=self.graph.predict(a);x=a[self.base].copy()
            for c in gr.columns[2:]:x[c]=gr[c].to_numpy()
            self._fit_cb('graph_offset',x,y-gr.graph_log_reference.to_numpy())
            self.nonlinear=ctx.nonlinear
            nl=self.nonlinear.predict(a);nx=a[self.base].copy()
            for c in nl.columns[2:]:nx[c]=nl[c].to_numpy()
            self._fit_cb('nonlinear_offset',nx,y-nl.nonlinear_log_reference.to_numpy())
            h=ctx.launches[~ctx.launches.outlet_id.isin(excluded)].copy()
            if set(h.outlet_id)&set(excluded):raise ValueError('Нарушено исключение проверочных точек из старых поставок.')
            hy=np.log1p(h.historical_target.to_numpy());href=h.peer_money_log_reference.to_numpy()
            self._fit_cb('historic_launch',h[self.pet_columns],hy-href,{'iterations':650,'l2_leaf_reg':20})
            self._fit_cb('historic_no_repeat',h[self.pet_columns],h.historical_target.eq(0).astype(int),{'iterations':500,'depth':4,'l2_leaf_reg':20,'loss_function':'Logloss'},classifier=True)
            x=a[self.pet_columns].copy();x['historical_launch_log_prediction']=np.maximum(0,self._cb('historic_launch',a)+ref);x['historical_no_repeat_probability']=self._cb('historic_no_repeat',a,True)
            self._fit_cb('transfer',x,y-ref)
            self._fit_cb('new_placement_zero',a[self.rich],(y==0).astype(int),{'iterations':500,'depth':3,'learning_rate':.03,'l2_leaf_reg':20,'loss_function':'Logloss'},classifier=True)
            self.global_zero_prior,self.sku_zero_priors=zero_priors(a,y)
            positive=y>0
            self._fit_cb('positive_quantiles',a.loc[positive,self.rich],y[positive]-ref[positive],{'iterations':650,'depth':4,'l2_leaf_reg':20,'loss_function':'MultiQuantile:alpha=0.1,0.25,0.5,0.75'})
        self.fit_audit={'validation_train_pairs':len(train),'historical_graph_pairs':int((~ctx.historical.outlet_id.isin(excluded)).sum()),'historical_launch_pairs':len(h),'excluded_validation_outlets':len(excluded),'historical_held_outlet_overlap':0,'nonlinear_source_all_past_pairs':len(ctx.historical),'nonlinear_future_focal_pair_overlap':0}
        return self

    def predict_logs(self,frame,components=False):
        ref=frame.peer_money_log_reference.to_numpy();n=len(frame)
        legacy_parts=[np.maximum(0,self._cb(name,frame)+ref) for name in ['legacy_mae','legacy_items','legacy_huber']]
        legacy=np.mean(legacy_parts,axis=0)
        history=np.zeros(n);xgb=np.zeros(n);graph=np.zeros(n);transfer=np.zeros(n);hurdle=np.zeros(n);is_pet=frame['group'].eq(PET_GROUP).to_numpy()
        other=np.flatnonzero(~is_pet);pets=np.flatnonzero(is_pet)
        with threadpool_limits(limits=4):
            if len(other):
                f=frame.iloc[other];r=ref[other];history[other]=np.maximum(0,self._cb('history',f)+r);xgb[other]=np.maximum(0,self.models['xgboost'].predict(self._xgb_frame(f))+r)
                gr=self.graph.predict(f);x=f[self.base].copy()
                for c in gr.columns[2:]:x[c]=gr[c].to_numpy()
                graph[other]=np.maximum(0,self._cb('graph_offset',x)+gr.graph_log_reference.to_numpy())
            if len(pets):
                f=frame.iloc[pets];r=ref[pets];x=f[self.pet_columns].copy();x['historical_launch_log_prediction']=np.maximum(0,self._cb('historic_launch',f)+r);x['historical_no_repeat_probability']=self._cb('historic_no_repeat',f,True)
                transfer[pets]=np.maximum(0,self._cb('transfer',x)+r)
                prior=f.sku_id.map(self.sku_zero_priors).fillna(self.global_zero_prior).to_numpy();probability=(self._cb('new_placement_zero',f,True)+prior)/2
                hurdle[pets]=mixture_median(self._cb('positive_quantiles',f)+r[:,None],probability)
        prediction=mix_logs(legacy,history,xgb,graph,transfer,hurdle,is_pet)
        if len(other):
            f=frame.iloc[other];nl=self.nonlinear.predict(f);nx=f[self.base].copy()
            for c in nl.columns[2:]:nx[c]=nl[c].to_numpy()
            nonlinear=np.maximum(0,self._cb('nonlinear_offset',nx)+nl.nonlinear_log_reference.to_numpy())
            prediction[other]=(prediction[other]+nonlinear)/2
        if not np.isfinite(prediction).all():raise ValueError('Некорректный прогноз ансамбля.')
        if components:return prediction,{'catboost_ensemble':legacy,'catboost_collaborative':legacy_parts[0],'catboost_items':legacy_parts[1],'catboost_smooth':legacy_parts[2]}
        return prediction

    def save(self,directory):
        directory.mkdir(parents=True,exist_ok=True)
        for name,m in self.models.items():m.save_model(str(directory/self.definitions[name]['model_file']))
        self.nonlinear.save(directory/'nonlinear')
        (directory/'item_graph.json').write_text(json.dumps(graph_to_dict(self.graph),ensure_ascii=False,allow_nan=False)+'\n')
        meta={'method':METHOD,'format_version':2,'model_count':len(self.models)+len(self.nonlinear.models),'main_components':len(self.models),'historical_source_models':len(self.nonlinear.models),'members':[dict(method=name,**d) for name,d in self.definitions.items()],
              'feature_columns':self.input_columns,'categorical_columns':self.categorical,'parameters':self.parameters,
              'base':self.base,'wide':self.wide,'history_columns':self.history_columns,'pet_columns':self.pet_columns,'rich':self.rich,
              'hr':self.hr,'fv':self.fv,'pf':self.pf,'category_values':self.category_values,'global_zero_prior':self.global_zero_prior,'sku_zero_priors':self.sku_zero_priors,
              'prediction_mode':'group_routed_log_ensemble','recipe':{'pets':'0.5*legacy +0.25*transfer +0.25*hurdle','others':'0.5*(0.5*((legacy+history+xgboost)/3)+0.5*graph_offset)+0.5*nonlinear_offset'},'fit_audit':self.fit_audit}
        (directory/'selected_model.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n');return meta

    @classmethod
    def load(cls,directory):
        from xgboost import XGBRegressor
        meta=json.loads((directory/'selected_model.json').read_text());obj=cls()
        for key in ['base','wide','history_columns','pet_columns','rich','hr','fv','pf','categorical_columns','feature_columns','parameters','category_values','global_zero_prior','sku_zero_priors']:
            setattr(obj,{'categorical_columns':'categorical','feature_columns':'input_columns'}.get(key,key),meta[key])
        obj.definitions={m['method']:{k:v for k,v in m.items() if k!='method'} for m in meta['members']}
        for name,d in obj.definitions.items():
            typ=XGBRegressor if d['engine']=='xgboost' else CatBoostClassifier if d['engine']=='catboost_classifier' else CatBoostRegressor
            m=typ(**d['parameters']) if d['engine']=='xgboost' else typ();m.load_model(str(directory/d['model_file']));obj.models[name]=m
        from metrix.nonlinear_transfer import NonlinearItemTransfer
        obj.nonlinear=NonlinearItemTransfer.load(directory/'nonlinear')
        obj.graph=graph_from_dict(json.loads((directory/'item_graph.json').read_text()));obj.fit_audit=meta['fit_audit'];return obj
