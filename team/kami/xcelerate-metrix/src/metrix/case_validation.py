"""Независимые от внешних ответов проверки риска и категорий; исторический тест пауз."""
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from metrix.features import make_validation_index, build_pair_features
from metrix.training import prepare_frame, predict_saved_model
from metrix.evaluation import regression_metrics
from metrix.plan_rules import existing_item_status, empirical_pack_risk, weak_pack


def predict_category_centers(training, held, count):
    """Quantiles and label medians learned only from training; held labels unused."""
    result = held[['outlet_id', 'sku_id']].copy()
    result['category'] = 'KA'
    result['category_prediction'] = np.nan
    result['center_support'] = 0
    for sku, part in held.groupby('sku_id'):
        train = training[training.sku_id.eq(sku)]
        if train.empty:
            raise ValueError('Нет обучающих ответов SKU для оценки категорий.')
        fallback = float(train.actual.median())
        normal = train[train.is_key_account.eq(0)]
        edges = np.unique(np.quantile(normal.prediction, np.arange(1,count)/count)) if len(normal) else np.array([])
        def labels(frame):
            bins = np.searchsorted(edges, frame.prediction, side='right')+1
            return np.where(frame.is_key_account.eq(1), 'KA', [f'P{i}' for i in bins])
        train = train.copy();train['category'] = labels(train)
        centers = train.groupby('category').actual.median()
        support = train.groupby('category').size()
        assigned = pd.Series(labels(part), index=part.index)
        result.loc[part.index,'category'] = assigned
        result.loc[part.index,'category_prediction'] = assigned.map(centers).fillna(fallback)
        result.loc[part.index,'center_support'] = assigned.map(support).fillna(0)
    return result


def run_nested_checks(config, output):
    paths = config['paths']
    features = pd.read_csv(paths['features_dir']/'pair_features.csv.gz')
    validation = pd.read_csv(paths['reports_dir']/'models/validation_predictions.csv')
    metadata = json.loads((paths['models_dir']/'selected_model.json').read_text())
    positions = pd.MultiIndex.from_frame(features[['outlet_id','sku_id']]).get_indexer(
        pd.MultiIndex.from_frame(validation[['outlet_id','sku_id']]))
    if (positions < 0).any(): raise ValueError('Нет признаков для проверочных пар.')
    X = prepare_frame(features.iloc[positions].reset_index(drop=True), metadata['feature_columns'], metadata['categorical_columns'])
    actual = validation.actual.to_numpy();target = np.log1p(actual)
    reference = X.peer_money_log_reference.to_numpy()
    best_context = None
    if metadata.get('format_version') == 2:
        from metrix.best_model import BestContext, BestEnsemble
        best_context = BestContext(config, features, validation)
    risk = np.full(len(validation),np.nan)
    category_predictions = {n:[] for n in [3,4,5]}
    evidence_tables = []
    for outer in sorted(validation.fold.unique()):
        train = np.flatnonzero(validation.fold.to_numpy()!=outer)
        held = np.flatnonzero(validation.fold.to_numpy()==outer)
        assert set(validation.outlet_id.iloc[train]).isdisjoint(validation.outlet_id.iloc[held])
        inner_folds = make_validation_index(validation.iloc[train][['outlet_id','sku_id']],8675309+int(outer),2).fold.to_numpy()
        inner_log = np.zeros(len(train))
        for inner in range(2):
            a = train[inner_folds!=inner];b = train[inner_folds==inner]
            logs = []
            assert set(validation.outlet_id.iloc[a]).isdisjoint(validation.outlet_id.iloc[b])
            if best_context is not None:
                selected = BestEnsemble(best_context).fit(a)
                inner_log[inner_folds==inner] = selected.predict_logs(best_context.frame.iloc[b])
            else:
                for member in metadata.get('members',[metadata]):
                    model = CatBoostRegressor(**member['parameters'])
                    model.fit(X.loc[a,member['feature_columns']],target[a]-reference[a],cat_features=member['categorical_columns'])
                    logs.append(np.maximum(0,model.predict(X.loc[b,member['feature_columns']])+reference[b]))
                inner_log[inner_folds==inner] = np.mean(logs,axis=0)
        inside = validation.iloc[train].copy()
        inside['prediction'] = np.expm1(inner_log)
        inside['outer_fold'] = int(outer)
        inside['log_residual'] = np.log1p(inside.actual)-inner_log
        evidence_tables.append(inside[['outer_fold','outlet_id','sku_id','prediction','actual','log_residual']])
        held_frame = validation.iloc[held].copy()
        for group, part in held_frame.groupby('group'):
            residuals = inside.loc[inside.group.eq(group),'log_residual'].to_numpy()
            risk[part.index] = empirical_pack_risk(part.prediction.to_numpy(),part.min_pack.to_numpy(),residuals)
        for count in category_predictions:
            scored = predict_category_centers(inside,held_frame,count)
            scored['fold'] = int(outer)
            category_predictions[count].append(scored)
        print(f'Проверка риска и категорий: внешняя часть {int(outer)+1}/5 готова.',flush=True)
    audit = validation.copy()
    audit['risk_bad_pack_nested'] = risk
    audit['actually_weak_pack'] = weak_pack(audit.actual,audit.min_pack)
    audit['viable_pack'] = ~audit.actually_weak_pack
    audit['excluded_from_new_pool'] = risk > .25
    audit['high_risk_do_not_sell'] = risk >= .7
    audit.to_csv(output/'new_pair_risk_validation.csv',index=False,float_format='%.12g')
    metrics=[]
    for name,mask in [('exclude_over_25pct',audit.excluded_from_new_pool),('do_not_sell_at_70pct',audit.high_risk_do_not_sell)]:
        for dimension,seg in [('overall','all'),*[('group',g) for g in sorted(audit.group.unique())]]:
            part = audit if dimension=='overall' else audit[audit.group.eq(seg)]
            selected = mask.loc[part.index]
            flagged=part[selected];viable=part[part.viable_pack]
            metrics.append({'rule':name,'dimension':dimension,'segment':seg,'n_pairs':len(part),
                'flagged_pairs':int(selected.sum()),'flagged_actually_weak':int(flagged.actually_weak_pack.sum()),
                'flagged_but_viable':int(flagged.viable_pack.sum()),'flagged_with_positive_units':int(flagged.actual.gt(0).sum()),
                'flagged_positive_but_weak':int((flagged.actual.gt(0)&flagged.actually_weak_pack).sum()),
                'weak_pack_precision':float(flagged.actually_weak_pack.mean()) if len(flagged) else None,
                'share_of_viable_pairs_flagged':float(flagged.viable_pack.sum()/len(viable)) if len(viable) else None,
                'actually_weak_pairs':int(part.actually_weak_pack.sum())})
    pd.DataFrame(metrics).to_csv(output/'risk_rules_by_segment.csv',index=False,float_format='%.12g')
    audit['risk_bin']=pd.cut(risk,[-.001,.1,.25,.5,.7,1.001],labels=['0–10%','10–25%','25–50%','50–70%','70–100%'])
    calibration=audit.groupby('risk_bin',observed=True).agg(n_pairs=('sku_id','size'),mean_risk=('risk_bad_pack_nested','mean'),actual_weak_share=('actually_weak_pack','mean'))
    calibration.to_csv(output/'risk_calibration.csv',float_format='%.12g')
    summaries=[]
    for count,tables in category_predictions.items():
        scored = pd.concat(tables,ignore_index=True).merge(validation[['outlet_id','sku_id','actual']],on=['outlet_id','sku_id'],validate='one_to_one')
        scored.to_csv(output/f'categories_{count}_held_out.csv',index=False,float_format='%.12g')
        summaries.append({'n_categories':count,'zero_support_fallbacks':int(scored.center_support.eq(0).sum()),
                          **regression_metrics(scored.actual,scored.category_prediction)})
    pd.DataFrame(summaries).to_csv(output/'categories_held_out_comparison.csv',index=False,float_format='%.12g')
    pd.concat(evidence_tables,ignore_index=True).to_csv(output/'inner_oof_evidence.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return metrics,summaries


def backtest_pauses(config,output):
    ship=pd.read_csv(config['paths']['processed_dir']/'shipments_clean.csv',parse_dates=['date'])
    results=[];examples=[]
    for cut in ['2026-07-31','2026-09-30']:
        date=pd.Timestamp(cut);future_end=date+pd.Timedelta(days=60)
        if future_end>pd.Timestamp(config['history_end']):raise ValueError('Неполный горизонт проверки пауз.')
        status=existing_item_status(ship,date).reset_index()
        future=ship[ship.date.gt(date)&ship.date.le(future_end)&ship.doc_type.eq('отгрузка')&ship.units.gt(0)]
        reordered=future.groupby(['outlet_id','sku_id']).size().rename('future_positive_shipments')
        status=status.merge(reordered,on=['outlet_id','sku_id'],how='left',validate='one_to_one')
        status['reordered_in_60d']=status.future_positive_shipments.fillna(0).gt(0)
        selected=status.action.eq('do_not_sell')
        results.append({'cutoff':cut,'horizon_end':str(future_end.date()),'known_pairs':len(status),'flagged_pairs':int(selected.sum()),
            'flagged_reordered_in_60d':int(status.loc[selected,'reordered_in_60d'].sum()),
            'flagged_reorder_rate':float(status.loc[selected,'reordered_in_60d'].mean()) if selected.any() else None,
            'not_flagged_reorder_rate':float(status.loc[~selected,'reordered_in_60d'].mean()),
            'share_of_active_pairs_flagged':float(status.loc[selected,'reordered_in_60d'].sum()/status.reordered_in_60d.sum()),
            'all_reordering_pairs':int(status.reordered_in_60d.sum())})
        status.loc[selected].assign(cutoff=cut).to_csv(output/f'pause_flags_{cut}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        examples.append(status[selected & status.reordered_in_60d].assign(cutoff=cut))
    pd.DataFrame(results).to_csv(output/'existing_pause_backtest.csv',index=False,float_format='%.12g')
    pd.concat(examples,ignore_index=True).to_csv(output/'existing_pause_false_alarms.csv',index=False,float_format='%.12g')
    return results


def category_history_sensitivity(config,output):
    from metrix.domain_features import build_domain_features
    from metrix.collaborative import build_collaborative_features
    from metrix.item_profiles import build_item_profiles
    from metrix.delivery import categories
    paths=config['paths'];old_end=pd.Timestamp(config['history_end']).replace(day=1)-pd.Timedelta(days=1)
    outlets=pd.read_csv(paths['processed_dir']/'outlets_clean.csv')
    opened=pd.to_datetime(outlets.opened_at)
    known=outlets[opened.isna()|opened.le(old_end)].copy()
    ship=pd.read_csv(paths['processed_dir']/'shipments_clean.csv',parse_dates=['date'])
    ship=ship[ship.date.le(old_end)&ship.outlet_id.isin(known.outlet_id)]
    skus=pd.read_csv(paths['data_dir']/'skus.csv')
    old_config={**config,'history_end':str(old_end.date())}
    f,_=build_pair_features(known,skus,ship,old_config)
    domain=build_domain_features(known,skus,ship,f,old_end)
    domain=domain.drop(columns=[c for c in domain if c in f and c not in ['outlet_id','sku_id']])
    f=f.merge(domain,on=['outlet_id','sku_id'],validate='one_to_one')
    cf=build_collaborative_features(known,skus,ship,f,f.peer_money_log_reference.to_numpy(),old_end,config['seed'])
    f=f.merge(cf,on=['outlet_id','sku_id'],validate='one_to_one')
    f=f.merge(build_item_profiles(known,skus,ship,f,old_end),on=['outlet_id','sku_id'],validate='one_to_one')
    from metrix.history_refinement import build_history_refinement
    from metrix.factor_views import build_factor_views
    from metrix.pet_features import build_pet_features
    for builder in [build_history_refinement,build_factor_views,build_pet_features]:
        extra=builder(known,skus,ship,f[['outlet_id','sku_id']],old_end)
        f=f.merge(extra,on=['outlet_id','sku_id'],validate='one_to_one')
    old=f[['outlet_id','sku_id','is_key_account','group']].copy();old['units_per_month']=predict_saved_model(f,paths['models_dir'])
    current=pd.read_csv(paths['reports_dir']/'models/all_pair_predictions.csv.gz')
    current=current[current.outlet_id.isin(known.outlet_id)].merge(known[['outlet_id','is_key_account']],on='outlet_id',validate='many_to_one')
    old_cats,_=categories(old,4);new_cats,_=categories(current,4)
    compare=old_cats.rename(columns={'category':'without_november'}).merge(new_cats.rename(columns={'category':'full_history'}),on=['outlet_id','sku_id'],validate='one_to_one')
    compare=compare.merge(old[['outlet_id','sku_id','group','is_key_account','units_per_month']].rename(columns={'units_per_month':'forecast_without_november'}),on=['outlet_id','sku_id'],validate='one_to_one')
    compare=compare.merge(current[['outlet_id','sku_id','units_per_month']].rename(columns={'units_per_month':'forecast_full_history'}),on=['outlet_id','sku_id'],validate='one_to_one')
    compare['category_changed']=compare.without_november.ne(compare.full_history)
    compare.to_csv(output/'category_without_november_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    by_group=compare.groupby('group').agg(n_pairs=('sku_id','size'),changed_pairs=('category_changed','sum'))
    by_group['changed_share']=by_group.changed_pairs/by_group.n_pairs
    by_group.to_csv(output/'category_without_november_by_group.csv',float_format='%.12g')
    compare.groupby(['without_november','full_history']).size().rename('n_pairs').to_csv(output/'category_transition_matrix.csv')
    ordinary=compare[compare.is_key_account.eq(0)]
    return {'old_history_end':str(old_end.date()),'compared_outlets':len(known),'excluded_later_opened_outlets':len(outlets)-len(known),
            'compared_pairs':len(compare),'ordinary_pairs':len(ordinary),'ordinary_changed_pairs':int(ordinary.category_changed.sum()),
            'ordinary_changed_share':float(ordinary.category_changed.mean()),
            'note':'Frozen final model; only history/features and quantile thresholds change on the same outlet universe. This is an ablation, not an October model trained without future validation labels.'}


def audit_fingerprint(config):
    paths=config['paths'];digest=hashlib.sha256()
    digest.update(json.dumps(config,sort_keys=True,default=str).encode())
    files=[paths['features_dir']/'pair_features.csv.gz',paths['reports_dir']/'models/validation_predictions.csv',
           paths['models_dir']/'selected_model.json',paths['reports_dir']/'models/all_pair_predictions.csv.gz',paths['processed_dir']/'shipments_clean.csv',
           paths['processed_dir']/'outlets_clean.csv',paths['data_dir']/'skus.csv']
    files += [Path(__file__).parent/name for name in ['case_validation.py','training.py','plan_rules.py','features.py','domain_features.py','collaborative.py','item_profiles.py','best_model.py','selected_training.py','item_graph.py','launch_history.py','history_refinement.py','factor_views.py','pet_features.py','nonlinear_transfer.py']]
    for source in files:
        with source.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def audit_outputs_match(output, summary, fingerprint):
    if summary.get('input_fingerprint')!=fingerprint:return False
    for name,expected in summary.get('output_sha256',{}).items():
        file=output/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:return False
    return bool(summary.get('output_sha256'))


def run_case_validation(config):
    start=time.perf_counter();output=config['paths']['reports_dir']/'case_validation';output.mkdir(parents=True,exist_ok=True)
    fingerprint=audit_fingerprint(config)
    summary_file=output/'summary.json'
    if summary_file.is_file():
        previous=json.loads(summary_file.read_text())
        if audit_outputs_match(output,previous,fingerprint):
            print('Проверки кейса: источники, код и контрольные суммы совпали; использован проверенный результат.',flush=True)
            return 0
    metrics,categories=run_nested_checks(config,output)
    pauses=backtest_pauses(config,output)
    sensitivity=category_history_sensitivity(config,output)
    summary={'risk_rules':[r for r in metrics if r['dimension']=='overall'],'categories_held_out':categories,
        'existing_pause_backtest':pauses,'category_history_sensitivity':sensitivity,
        'nested_design':'5 outer outlet folds, each with 2 inner outlet folds; risk residuals and category centers use only outer training future-placement labels; nonlinear source pretraining uses permitted past data and has no future focal-pair targets',
        'official_S2_S3_available':False,'production_policy_changed':True,'elapsed_seconds':round(time.perf_counter()-start,2),
        'input_fingerprint':fingerprint,'output_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(output.glob('*.csv*'))}}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(f'Проверки кейса готовы за {summary["elapsed_seconds"]} с.',flush=True)
    return 0
