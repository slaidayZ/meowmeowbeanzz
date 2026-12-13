"""Reproduce the selected ensemble, evaluate grouped folds, and score the entire matrix."""
import json,time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import catboost,xgboost
from metrix.best_model import BestContext,BestEnsemble,METHOD
from metrix.training import MODEL_COLUMNS,COMPACT_PARAMS,group_shifts,apply_shifts,prepare_frame,predict_saved_model
from metrix.forecasting import StarterBaseline
from metrix.evaluation import regression_metrics,metric_breakdowns
from metrix.features import make_validation_index


def run_selected_training(config):
    start=time.perf_counter();p=config['paths'];output=p['reports_dir']/'models';output.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(p['features_dir']/'pair_features.csv.gz');v=pd.read_csv(p['data_dir']/'val_pairs.csv').merge(pd.read_csv(p['features_dir']/'validation_index.csv'),on=['outlet_id','sku_id'],validate='one_to_one');v['actual']=v.units_per_month
    ctx=BestContext(config,f,v);a=ctx.frame;y=ctx.target;folds=v.fold.to_numpy()
    predictions={k:np.zeros(len(v)) for k in ['group_calibration','catboost_compact','catboost_collaborative','catboost_items','catboost_smooth','catboost_ensemble',METHOD]}
    starter=StarterBaseline().fit(pd.read_csv(p['data_dir']/'shipments.csv'),pd.read_csv(p['data_dir']/'outlets.csv'),config['history_end']);predictions['starter']=starter.predict(v)
    audits=[]
    for fold in sorted(v.fold.unique()):
        train=np.flatnonzero(folds!=fold);held=np.flatnonzero(folds==fold)
        m=BestEnsemble(ctx).fit(train);lp,components=m.predict_logs(a.iloc[held],True);predictions[METHOD][held]=np.expm1(lp)
        for name,values in components.items():predictions[name][held]=np.expm1(values)
        shifts=group_shifts(a.loc[train,'group'],v.actual.to_numpy()[train],predictions['starter'][train]);predictions['group_calibration'][held]=apply_shifts(a.loc[held,'group'],predictions['starter'][held],shifts)
        compact=CatBoostRegressor(**{**m.parameters,**COMPACT_PARAMS});x=prepare_frame(a,MODEL_COLUMNS,[c for c in MODEL_COLUMNS if c in m.categorical]);compact.fit(x.iloc[train],y[train],cat_features=[c for c in MODEL_COLUMNS if c in m.categorical]);predictions['catboost_compact'][held]=np.expm1(np.maximum(0,compact.predict(x.iloc[held])))
        audits.append({'fold':int(fold),**m.fit_audit});print(f'Выбранный ансамбль: часть {int(fold)+1}/5, прошло {time.perf_counter()-start:.0f} с.',flush=True)
    order=['starter','group_calibration','catboost_compact','catboost_collaborative','catboost_items','catboost_smooth','catboost_ensemble',METHOD]
    comparison=pd.DataFrame([{'method':name,**regression_metrics(v.actual,predictions[name])} for name in order]);comparison.to_csv(output/'comparison.csv',index=False,float_format='%.12g')
    if comparison.set_index('method').loc[METHOD,'log_mae']>=comparison.set_index('method').loc['catboost_ensemble','log_mae']:raise ValueError('Новая выбранная модель не превзошла прежний ансамбль.')
    oof=v.copy()
    for name in order:oof[name]=predictions[name]
    oof['prediction']=predictions[METHOD];outlets=pd.read_csv(p['data_dir']/'outlets.csv');skus=pd.read_csv(p['data_dir']/'skus.csv')
    oof=oof.merge(outlets[['outlet_id','type','opened_at','is_key_account']],on='outlet_id',validate='many_to_one').merge(skus[['sku_id','group','min_pack','price_kzt']],on='sku_id',validate='many_to_one');oof['outlet_age_group']=np.where(oof.opened_at.notna(),'recently_opened','established');oof['log_error']=abs(np.log1p(oof.prediction)-np.log1p(oof.actual))
    oof.to_csv(output/'validation_predictions.csv',index=False,float_format='%.12g');metric_breakdowns(oof).to_csv(output/'metrics_by_segment.csv',index=False,float_format='%.12g');oof.nlargest(3,'log_error').to_csv(output/'largest_errors.csv',index=False,float_format='%.12g')
    products=[]
    for sku,part in oof.groupby('sku_id',sort=True):
        products.append({'sku_id':sku,'name':skus.set_index('sku_id').loc[sku,'name'],'group':part.group.iloc[0],'zero_actuals':int(part.actual.eq(0).sum()),**regression_metrics(part.actual,part.prediction)})
    pd.DataFrame(products).to_csv(output/'errors_by_product.csv',index=False,float_format='%.12g')
    # Refit the SAME selected recipe on every permitted answer; no cached test forecasts used.
    fitted=BestEnsemble(ctx).fit(np.arange(len(v)));metadata=fitted.save(p['models_dir']);final=np.expm1(fitted.predict_logs(f));loaded=predict_saved_model(f,p['models_dir']);np.testing.assert_allclose(final,loaded,rtol=1e-12,atol=1e-12)
    all_pred=f[['outlet_id','sku_id']].copy();all_pred['units_per_month']=loaded;all_pred.to_csv(output/'all_pair_predictions.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    test=pd.read_csv(p['data_dir']/'test_pairs.csv').merge(all_pred,on=['outlet_id','sku_id'],validate='one_to_one');test.to_csv(output/'test_predictions.csv',index=False,float_format='%.12g')
    # Confirm exact promotion against the frozen research recipe for this original case.
    reference=p['reports_dir']/'round48/candidate_forecast.csv';promotion={}
    if reference.exists():
        ref=pd.read_csv(reference);joined=test.merge(ref,on=['outlet_id','sku_id'],suffixes=('','_research'),validate='one_to_one');difference=np.abs(joined.units_per_month-joined.units_per_month_research);promotion={'max_test_difference_vs_research':float(difference.max()),'test_predictions_match_research':bool(np.allclose(joined.units_per_month,joined.units_per_month_research,rtol=1e-6,atol=1e-6))}
        if not promotion['test_predictions_match_research']:raise ValueError(f'Перенос изменил исследовательский прогноз: {promotion}')
    # Alternate outlet split is recomputed, not copied from saved experimental predictions.
    altfolds=make_validation_index(v[['outlet_id','sku_id']],137,5).fold.to_numpy();alternate=np.zeros(len(v))
    for fold in range(5):
        held=np.flatnonzero(altfolds==fold);train=np.flatnonzero(altfolds!=fold);alt=BestEnsemble(ctx).fit(train);alternate[held]=np.expm1(alt.predict_logs(a.iloc[held]));print(f'Дополнительное разбиение: часть {fold+1}/5, прошло {time.perf_counter()-start:.0f} с.',flush=True)
    altframe=oof[['outlet_id','sku_id','actual','group','type','outlet_age_group']].copy();altframe['prediction']=alternate;altframe['fold']=altfolds;altframe.to_csv(output/'alternate_validation_predictions.csv',index=False,float_format='%.12g')
    robust={'original':regression_metrics(v.actual,predictions[METHOD]),'alternate':regression_metrics(v.actual,alternate),'note':'Same 2000 answers, different outlet partitions; not an independent hidden test.'};(output/'robustness.json').write_text(json.dumps(robust,ensure_ascii=False,indent=2)+'\n')
    importances={}
    for name,model in fitted.models.items():
        values=model.feature_importances_
        for col,value in zip(fitted.definitions[name]['feature_columns'],values):importances[col]=importances.get(col,0)+float(value)/len(fitted.models)
    pd.DataFrame(importances.items(),columns=['feature','importance']).sort_values('importance',ascending=False).to_csv(output/'feature_importance.csv',index=False)
    summary={'selected_method':METHOD,'catboost_version':catboost.__version__,'xgboost_version':xgboost.__version__,'feature_columns':metadata['feature_columns'],'categorical_columns':metadata['categorical_columns'],'members':metadata['members'],'parameters':fitted.parameters,'prediction_mode':metadata['prediction_mode'],'model_count':metadata['model_count'],'recipe':metadata['recipe'],'metrics':comparison.set_index('method').to_dict('index'),'validation':'5 outlet folds, fixed iterations, no outer early stopping','selection_note':'Architecture selected on shared OOF labels; alternate split is robustness, not independent evaluation.','robustness':robust,'all_pairs_scored':len(all_pred),'promotion':promotion,'fold_audit':audits}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n');(output/'runtime.json').write_text(json.dumps({'training_and_prediction_seconds':round(time.perf_counter()-start,2)})+'\n')
    lines=['# Выбранная модель','',f'Основная модель: {METHOD}; 12 основных компонентов и 40 исторических моделей товаров. Входов: {len(metadata["feature_columns"])}.','',f'MAE(log1p): {robust["original"]["log_mae"]:.6f}; второе разбиение: {robust["alternate"]["log_mae"]:.6f}.','', 'Для кормов: 0.5 прежнего CatBoost + 0.25 исторического переноса + 0.25 медианы смеси нуля и положительных квантилей. Для остальных: половина трёх прогнозных представлений (прежний ансамбль / новая история / XGBoost) и поправки к линейному/нелинейному историческому переносу. Половина предыдущего ансамбля сочетается с половиной нового нелинейного прогноза. Все сочетания в log1p, компоненты ограничиваются снизу нулём.','',f'Прогноз пересчитан для всех {len(all_pred):,} пар; рекомендации выбираются из полного допустимого пула, а не только из test. Сохранённые модели перезагружены и дают те же прогнозы.','', 'Будущие ответы внешних точек исключены из обучения. Нелинейный источник использует все разрешённые прошлые отгрузки, причём будущая пара в нём отсутствует; прежние вспомогательные задачи дополнительно исключают проверяемые точки. Отсутствующая отгрузка неизвестного товара не объявляется нулевым спросом. Оба разбиения используют те же 2000 ответов; скрытая точность неизвестна.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    from metrix.error_analysis import write_error_analysis
    write_error_analysis(oof,output)
    write_focus_current(oof,altframe,p['reports_dir']/'focus_groups')
    print(comparison[['method','log_mae','wape']].to_string(index=False),flush=True);return 0


def write_focus_current(oof,alternate,output):
    output.mkdir(parents=True,exist_ok=True);rows=[]
    for split,f in [('original',oof),('alternate',alternate)]:
        for sku,q in f[f.group.isin(['Корма для животных','Шоколад плиточный'])].groupby('sku_id'):
            rows.append({'split':split,'sku_id':sku,'group':q.group.iloc[0],**regression_metrics(q.actual,q.prediction)})
    pd.DataFrame(rows).to_csv(output/'current_sku_errors.csv',index=False)
    text=['# Корма и шоколад: выбранная основная модель','', 'Здесь текущие результаты после переноса лучшего исследовательского кандидата в общий запуск. Другие файлы экспериментов в этой папке относятся к более ранним версиям.','', '| Разбиение | Группа | MAE(log1p) |','|---|---|---:|']
    for split,f in [('original',oof),('alternate',alternate)]:
        for group in ['Корма для животных','Шоколад плиточный']:
            q=f[f.group.eq(group)];text.append(f'| {split} | {group} | {regression_metrics(q.actual,q.prediction)["log_mae"]:.6f} |')
    text+=['','Для кормов сохранён специализированный рецепт, для шоколада принят новый перенос связей. S39 и редкие крупные сетевые объёмы остаются сложными. Таблица каждого SKU — current_sku_errors.csv; полный разбор — ../models/error_analysis.md.','', 'История исследований и отклонённых вариантов: ../pet_refinement/README.md и ../domain_adaptation/README.md. Их старые метрики основной модели приведены как исторический контекст.']
    (output/'README.md').write_text('\n'.join(text)+'\n')
