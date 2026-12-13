"""Сравнение простых моделей с CatBoost поправки к историческому ориентиру."""

import json
import time

import catboost
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

from metrix.evaluation import regression_metrics, metric_breakdowns
from metrix.forecasting import StarterBaseline


MODEL_COLUMNS = [
    "sku_id", "type", "district", "locality", "group", "area_m2", "checkouts",
    "is_key_account", "price_kzt", "min_pack", "known_outlet_age_days", "history_exposure_days",
    "point_other_n_skus", "target_group_other_n_skus", "point_other_n_groups",
    "point_other_gross_units_per_30d_all", "point_other_gross_units_per_30d_recent",
    "point_other_gross_amount_all", "point_other_trusted_units_all",
    "target_group_other_gross_units_per_30d_all", "target_group_other_gross_units_per_30d_recent",
    "target_group_other_gross_amount_all", "target_group_other_trusted_units_all",
    "point_other_amount_trend_ratio", "target_group_other_amount_trend_ratio",
    "point_other_return_unit_ratio", "point_other_flagged_row_share",
    "point_other_days_since_last_order", "point_other_mean_order_gap_days",
    "target_group_other_days_since_last_order", "target_group_other_mean_order_gap_days",
    "other_history_available", "target_group_other_history_available",
    "sku_peer_mean_trusted_units_per_30d", "sku_type_peer_mean_trusted_units_per_30d",
    "sku_peer_n_outlets", "sku_type_peer_n_outlets",
]


IMPROVED_COLUMNS = ['sku_id', 'type', 'district', 'locality', 'group', 'area_m2', 'checkouts', 'is_key_account',
 'price_kzt', 'min_pack', 'known_outlet_age_days', 'history_exposure_days', 'point_other_n_skus',
 'target_group_other_n_skus', 'point_other_n_groups', 'point_other_gross_units_per_30d_all',
 'point_other_gross_units_per_30d_recent', 'point_other_gross_amount_all',
 'point_other_trusted_units_all', 'target_group_other_gross_units_per_30d_all',
 'target_group_other_gross_units_per_30d_recent', 'target_group_other_gross_amount_all',
 'target_group_other_trusted_units_all', 'point_other_amount_trend_ratio',
 'target_group_other_amount_trend_ratio', 'point_other_return_unit_ratio',
 'point_other_flagged_row_share', 'point_other_days_since_last_order',
 'point_other_mean_order_gap_days', 'target_group_other_days_since_last_order',
 'target_group_other_mean_order_gap_days', 'other_history_available',
 'target_group_other_history_available', 'sku_peer_mean_trusted_units_per_30d',
 'sku_type_peer_mean_trusted_units_per_30d', 'sku_peer_n_outlets', 'sku_type_peer_n_outlets',
 'weight_kg', 'product_family', 'product_animal', 'product_form', 'product_premium', 'price_per_kg',
 'min_pack_value', 'peer_money_log_median_sku', 'peer_money_log_median_type',
 'peer_money_log_reference', 'group_affinity_median', 'group_affinity_mean',
 'group_affinity_spread', 'point_affinity_median', 'animal_affinity_median', 'form_affinity_median',
 'family_affinity_median', 'group_quantity_affinity_median', 'group_money_rate_median',
 'group_profile_support', 'animal_profile_support', 'family_profile_support',
 'group_reference_log_prediction', 'collaborative_affinity', 'collaborative_log_reference',
 'collaborative_history_items']
OFFSET_COLUMN = "peer_money_log_reference"
COMPACT_PARAMS = {"iterations": 500, "depth": 4, "learning_rate": .04, "l2_leaf_reg": 10, "thread_count": 4}



def group_shifts(groups, actual, baseline):
    residual = np.log1p(actual) - np.log1p(baseline)
    return {"global": float(np.median(residual)),
            "groups": pd.DataFrame({"group": np.asarray(groups), "r": residual}).groupby("group").r.median().to_dict()}


def apply_shifts(groups, baseline, shifts):
    offset = pd.Series(np.asarray(groups)).map(shifts["groups"]).fillna(shifts["global"]).to_numpy()
    return np.maximum(0, np.expm1(np.log1p(baseline) + offset))

def prepare_frame(features, columns, categorical):
    X = features[columns].copy()
    for column in categorical:
        X[column] = X[column].fillna('unknown').astype(str)
    return X


def aggregate_log_predictions(log_predictions):
    """Equal weights, clipping each member before averaging, as evaluated in CV."""
    return np.expm1(np.maximum(0, np.asarray(log_predictions)).mean(axis=0))


def predict_saved_model(features, model_dir):
    metadata = json.loads((model_dir / 'selected_model.json').read_text())
    if metadata.get('format_version') == 2:
        from metrix.best_model import BestEnsemble
        return np.expm1(BestEnsemble.load(model_dir).predict_logs(features))
    if metadata['method'] in ['starter', 'group_calibration']:
        raise ValueError('Для стартового прогноза нужна история, а не только сохранённый CatBoost.')
    members = metadata.get('members', [metadata])
    predictions = []
    for member in members:
        X = prepare_frame(features, member['feature_columns'], member['categorical_columns'])
        model = CatBoostRegressor()
        model.load_model(str(model_dir / member['model_file']))
        prediction = model.predict(X)
        if member['prediction_mode'] == 'log_residual':
            prediction += features[member['offset_column']].to_numpy()
        predictions.append(prediction)
    return aggregate_log_predictions(predictions)


def run_legacy_training(config):
    started = time.perf_counter()
    paths = config['paths']
    raw, output, model_dir = paths['data_dir'], paths['reports_dir'] / 'models', paths['models_dir']
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(paths['features_dir'] / 'pair_features.csv.gz')
    schema = json.loads((paths['features_dir'] / 'schema.json').read_text())
    skus = pd.read_csv(raw / 'skus.csv')
    item_columns = IMPROVED_COLUMNS + [f'item_{kind}_{sku}' for kind in ['money_log', 'affinity'] for sku in skus.sku_id]
    specs = {
        'catboost_collaborative': {'columns': IMPROVED_COLUMNS, 'loss': 'MAE', 'file': 'catboost.cbm'},
        'catboost_items': {'columns': item_columns, 'loss': 'MAE', 'file': 'catboost_items.cbm'},
        'catboost_smooth': {'columns': IMPROVED_COLUMNS, 'loss': 'Huber:delta=0.5', 'file': 'catboost_smooth.cbm'},
    }
    if not set(item_columns).issubset(schema['feature_columns']):
        raise ValueError('Не хватает признаков ансамбля; выполните этап features.')
    categorical = [c for c in item_columns if c in schema['categorical_columns']]
    X = prepare_frame(features, item_columns, categorical)
    validation = pd.read_csv(raw / 'val_pairs.csv').merge(
        pd.read_csv(paths['features_dir'] / 'validation_index.csv'),
        on=['outlet_id', 'sku_id'], validate='one_to_one')
    positions = pd.MultiIndex.from_frame(features[['outlet_id', 'sku_id']]).get_indexer(
        pd.MultiIndex.from_frame(validation[['outlet_id', 'sku_id']]))
    if (positions < 0).any() or not validation.groupby('outlet_id').fold.nunique().eq(1).all():
        raise ValueError('Нарушена проверка по точкам.')
    train_X = X.iloc[positions].reset_index(drop=True)
    actual = validation.units_per_month.to_numpy()
    target, reference = np.log1p(actual), train_X[OFFSET_COLUMN].to_numpy()
    groups = train_X['group']
    outlets = pd.read_csv(raw / 'outlets.csv')
    baseline_model = StarterBaseline().fit(pd.read_csv(raw / 'shipments.csv'), outlets, config['history_end'])
    baseline = baseline_model.predict(validation)
    predictions = {name: np.full(len(actual), np.nan) for name in ['group_calibration', 'catboost_compact', *specs]}
    predictions['starter'] = baseline
    params = {**config['model'], 'loss_function': 'MAE', 'random_seed': config['seed'],
              'allow_writing_files': False, 'verbose': False, 'task_type': 'CPU'}
    for fold in sorted(validation.fold.unique()):
        held = validation.fold.to_numpy() == fold
        shifts = group_shifts(groups[~held], actual[~held], baseline[~held])
        predictions['group_calibration'][held] = apply_shifts(groups[held], baseline[held], shifts)
        model = CatBoostRegressor(**{**params, **COMPACT_PARAMS})
        model.fit(train_X.loc[~held, MODEL_COLUMNS], target[~held],
                  cat_features=[c for c in MODEL_COLUMNS if c in categorical])
        predictions['catboost_compact'][held] = np.maximum(0, np.expm1(model.predict(train_X.loc[held, MODEL_COLUMNS])))
        for name, spec in specs.items():
            model = CatBoostRegressor(**{**params, 'loss_function': spec['loss']})
            model.fit(train_X.loc[~held, spec['columns']], target[~held] - reference[~held],
                      cat_features=[c for c in spec['columns'] if c in categorical])
            predictions[name][held] = np.maximum(0, np.expm1(model.predict(train_X.loc[held, spec['columns']]) + reference[held]))
        print(f"Проверка ансамбля: часть {int(fold)+1}/{config['validation_folds']} готова.", flush=True)
    predictions['catboost_ensemble'] = aggregate_log_predictions([np.log1p(predictions[name]) for name in specs])
    order = ['starter', 'group_calibration', 'catboost_compact', *specs, 'catboost_ensemble']
    comparison = pd.DataFrame([{'method': name, **regression_metrics(actual, predictions[name])} for name in order])
    comparison.to_csv(output / 'comparison.csv', index=False, float_format='%.12g')
    winner = comparison.sort_values(['log_mae', 'method']).iloc[0]['method']
    oof = validation.copy()
    oof['actual'] = actual
    for name in order:
        oof[name] = predictions[name]
    oof['prediction'] = predictions[winner]
    oof = oof.merge(outlets[['outlet_id', 'type', 'opened_at', 'is_key_account']], on='outlet_id', validate='many_to_one')
    oof = oof.merge(skus[['sku_id', 'group', 'min_pack', 'price_kzt']], on='sku_id', validate='many_to_one')
    oof['outlet_age_group'] = np.where(oof.opened_at.notna(), 'recently_opened', 'established')
    oof['log_error'] = np.abs(np.log1p(oof.prediction)-target)
    oof.to_csv(output / 'validation_predictions.csv', index=False, float_format='%.12g')
    metric_breakdowns(oof).to_csv(output / 'metrics_by_segment.csv', index=False, float_format='%.12g')
    oof.nlargest(3, 'log_error').to_csv(output / 'largest_errors.csv', index=False, float_format='%.12g')
    shifts = group_shifts(groups, actual, baseline)
    (model_dir / 'group_calibration.json').write_text(json.dumps(shifts, ensure_ascii=False, indent=2)+'\n')
    chosen = list(specs) if winner == 'catboost_ensemble' else [winner] if winner in specs else ['catboost_compact']
    members, importance, direct_logs = [], {}, []
    for name in chosen:
        spec = specs.get(name, {'columns': MODEL_COLUMNS, 'loss': 'MAE', 'file': 'catboost.cbm'})
        residual = name in specs
        settings = {**params, 'loss_function': spec['loss']}
        if not residual:
            settings.update(COMPACT_PARAMS)
        cat = [c for c in spec['columns'] if c in categorical]
        model = CatBoostRegressor(**settings)
        model.fit(train_X[spec['columns']], target-reference if residual else target, cat_features=cat)
        model.save_model(str(model_dir / spec['file']))
        members.append({'method': name, 'feature_columns': spec['columns'], 'categorical_columns': cat,
                        'prediction_mode': 'log_residual' if residual else 'log_direct',
                        'offset_column': OFFSET_COLUMN if residual else None,
                        'model_file': spec['file'], 'parameters': settings})
        direct_logs.append(model.predict(X[spec['columns']]) + (X[OFFSET_COLUMN].to_numpy() if residual else 0))
        for c, value in zip(spec['columns'], model.feature_importances_):
            importance[c] = importance.get(c, 0) + value / len(chosen)
    selected_columns = list(dict.fromkeys(c for member in members for c in member['feature_columns']))
    metadata = {'method': winner, 'members': members, 'feature_columns': selected_columns,
                'categorical_columns': [c for c in selected_columns if c in categorical],
                'prediction_mode': 'equal_clipped_log1p' if len(members)>1 else members[0]['prediction_mode'],
                'offset_column': OFFSET_COLUMN, 'model_file': members[0]['model_file']}
    (model_dir / 'selected_model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    if winner in specs or winner in ['catboost_ensemble', 'catboost_compact']:
        final_predictions = predict_saved_model(features, model_dir)
        if not np.allclose(final_predictions, aggregate_log_predictions(direct_logs), rtol=1e-12, atol=1e-12):
            raise ValueError('Сохранённый ансамбль не воспроизводит прогноз.')
    else:
        final_predictions = baseline_model.predict(features)
        if winner == 'group_calibration':
            final_predictions = apply_shifts(features['group'], final_predictions, shifts)
    if not np.isfinite(final_predictions).all():
        raise ValueError('Некорректные итоговые прогнозы.')
    final = features[['outlet_id', 'sku_id']].copy()
    final['units_per_month'] = final_predictions
    final.to_csv(output / 'all_pair_predictions.csv.gz', index=False, float_format='%.12g', compression={'method':'gzip','mtime':0})
    pd.read_csv(raw / 'test_pairs.csv').merge(final, on=['outlet_id', 'sku_id'], validate='one_to_one').to_csv(output / 'test_predictions.csv', index=False, float_format='%.12g')
    pd.DataFrame(list(importance.items()), columns=['feature','importance']).sort_values('importance', ascending=False).to_csv(output / 'feature_importance.csv', index=False)
    summary = {'selected_method':winner, 'catboost_version':catboost.__version__,
               'feature_columns':selected_columns, 'categorical_columns':metadata['categorical_columns'],
               'parameters':members[0]['parameters'], 'members':members,
               'prediction_mode':metadata['prediction_mode'], 'offset_column':OFFSET_COLUMN,
               'validation':'5 folds by outlet; fixed iterations; no outer holdout early stopping',
               'selection_note':'Feature/loss/ensemble hypotheses selected on shared OOF labels. Alternate grouped split is a robustness check on the same labels, not an independent test.',
               'metrics':comparison.set_index('method').to_dict('index')}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    lines = ['# Сравнение прогнозов', '', f'Выбран {winner}; {len(members)} модели, {len(selected_columns)} различных входных признака.', '',
        '| Метод | MAE log1p ↓ | WAPE ↓ | В пределах ±30% ↑ | Прогноз / факт |','|---|---:|---:|---:|---:|']
    for row in comparison.itertuples():
        lines.append(f'| {row.method} | {row.log_mae:.6f} | {row.wape:.1%} | {row.within_30pct:.1%} | {row.prediction_to_actual:.3f} |')
    lines += ['', 'Ансамбль: равное среднее трёх неотрицательных лог-прогнозов. Две модели используют MAE (63 агрегатных признака / 143 признака с отдельной историей соседних SKU), третья — Huber(delta=0.5) на 63 признаках. У каждой 900 деревьев глубины 5, seed=42.',
        'Все модели учат log1p(ответа) минус исторический ориентир SKU/типа. Ориентир прибавляется обратно при прогнозе. Пустая история других SKU остаётся NaN. Целевой SKU исключён из профилей точки; общие факторы используют только прошлую историю.',
        'Обучение и проверка разделены по точкам. Ни ранняя остановка, ни подбор числа деревьев по внешнему fold не используются. Проверено несколько гипотез, поэтому OOF-оценка не является независимым скрытым тестом.',
        'Разбор кормов/шоколада и отклонённых гипотез — ../focus_groups/README.md. Полный разбор до/после прежнего компактного CatBoost — error_analysis.md.',
        'Модели и метаданные находятся в models/. predict_saved_model восстанавливает все члены, прибавляет ориентир и усредняет прогнозы в правильном масштабе.',
        'Категории и рекомендации пересчитываются по выбранному прогнозу. Полного оценщика S2/S3 нет. Отгрузки не равны продажам с полки; прогноз не гарантирует прибыль.']
    (output / 'README.md').write_text('\n'.join(lines)+'\n')
    from metrix.error_analysis import write_error_analysis
    write_error_analysis(oof, output)
    from metrix.focus_analysis import write_focus_report
    write_focus_report(oof, features, skus, paths['reports_dir'] / 'focus_groups')
    elapsed = time.perf_counter()-started
    (output / 'runtime.json').write_text(json.dumps({'training_and_prediction_seconds':round(elapsed,2)})+'\n')
    print(comparison[['method','log_mae','wape']].to_string(index=False), flush=True)
    print(f'Выбран {winner}; обучение и прогноз: {elapsed:.1f} с.', flush=True)
    return 0


def run_training(config):
    from metrix.selected_training import run_selected_training
    return run_selected_training(config)
