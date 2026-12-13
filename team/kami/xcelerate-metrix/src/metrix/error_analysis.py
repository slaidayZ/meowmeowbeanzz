"""Paired OOF diagnostics; describes associations, never asserts hidden causes."""
import numpy as np
import pandas as pd

from metrix.evaluation import regression_metrics


def write_error_analysis(oof, output):
    frame = oof.copy()
    old = np.abs(np.log1p(frame.actual) - np.log1p(frame.catboost_compact))
    new = np.abs(np.log1p(frame.actual) - np.log1p(frame.prediction))
    frame['old_log_error'] = old
    frame['error_change'] = new - old
    frame['volume_band'] = pd.cut(frame.actual, [-1, 0, 2, 5, 15, 50, 200, np.inf],
                                   labels=['0', '(0,2]', '(2,5]', '(5,15]', '(15,50]', '(50,200]', '>200'])
    rows = []
    for dimension in ['group', 'type', 'sku_id', 'outlet_age_group', 'volume_band', 'fold']:
        for value, part in frame.groupby(dimension, observed=True):
            before = regression_metrics(part.actual, part.catboost_compact)
            after = regression_metrics(part.actual, part.prediction)
            rows.append({'dimension': dimension, 'segment': value, 'n_pairs': len(part),
                         'before_log_mae': before['log_mae'], 'after_log_mae': after['log_mae'],
                         'change': after['log_mae'] - before['log_mae'],
                         'before_wape': before['wape'], 'after_wape': after['wape'],
                         'actual_units': part.actual.sum(), 'predicted_units': part.prediction.sum()})
    segments = pd.DataFrame(rows)
    segments.to_csv(output / 'error_segments_before_after.csv', index=False, float_format='%.12g')
    frame.sort_values('log_error', ascending=False).to_csv(output / 'error_pairs_before_after.csv', index=False, float_format='%.12g')
    # Cluster bootstrap: all validation pairs from a shop stay together.
    clustered = frame.groupby('outlet_id').agg(delta_sum=('error_change', 'sum'), n=('sku_id', 'size'))
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(clustered), (2000, len(clustered)))
    deltas = clustered.delta_sum.to_numpy()[indices].sum(axis=1) / clustered.n.to_numpy()[indices].sum(axis=1)
    low, high = np.quantile(deltas, [.025, .975])
    before = regression_metrics(frame.actual, frame.catboost_compact)
    after = regression_metrics(frame.actual, frame.prediction)
    lines = ['# Где ошибается модель', '',
        f"На 2000 OOF-парах: MAE(log1p) {before['log_mae']:.6f} → {after['log_mae']:.6f}; WAPE {before['wape']:.1%} → {after['wape']:.1%}.",
        f"Улучшение основной ошибки: {(1-after['log_mae']/before['log_mae']):.1%}. Доля положительных ответов в ±30%: {before['within_30pct']:.1%} → {after['within_30pct']:.1%}.",
        f"На {int((new < old).sum())} парах ошибка меньше, на {int((new > old).sum())} — больше. Среднее улучшение не означает улучшение каждой рекомендации.", '',
        f"Ориентировочный 95% интервал изменения ошибки по бутстрэпу точек: [{low:.4f}; {high:.4f}]. Он условен для уже выбранных OOF-прогнозов: не учитывает перебор гипотез и переобучение модели в каждой выборке.",
        'Альтернативное разбиение тех же ответов проверяет устойчивость, но не заменяет независимый скрытый тест. Проверка последнего ансамбля — reports/models/robustness.json; предыдущие эксперименты — reports/domain_adaptation/README.md.', '',
        '## Разрезы', '', '| Сегмент | Пар | До | После | Изменение |', '|---|---:|---:|---:|---:|']
    for row in segments[segments.dimension.isin(['group', 'volume_band', 'outlet_age_group'])].itertuples():
        lines.append(f'| {row.dimension}: {row.segment} | {row.n_pairs} | {row.before_log_mae:.4f} | {row.after_log_mae:.4f} | {row.change:+.4f} |')
    lines += ['', '## Что изменено и почему', '',
        '1. Исторические средние темпы заменены/дополнены робастными медианами SKU и типа точки. Сумма документов делится на каталожную цену только как отдельный денежный прокси; подозрительные штуки не переписываются.',
        '2. Добавлены признаки вида, формы и размера товара: внутри одной группы разные SKU не обязаны иметь одинаковый спрос.',
        '3. Маскированная факторизация выявляет предпочтения по совместной истории других товаров. Пустая ячейка не считается нулевым спросом. При кодировании точки целевой SKU исключается, общие товарные факторы обучаются только на прошлом.',
        '4. CatBoost учит поправку к историческому ориентиру в логарифмах. Так он переносит информацию о характерном масштабе SKU без необходимости заново восстанавливать её из небольшого числа ответов.',
        '5. Сохранены проверка по точкам, фиксированное число деревьев и воспроизводимый seed. Прямое добавление всех признаков и линейная модель были слабее. На предыдущем этапе ансамбль двух seed не был принят из-за малого выигрыша. Теперь принят проверенный ансамбль CatBoost + XGBoost и исторического переноса связей товаров. Для кормов сохранён специализированный рецепт нуля/положительных квантилей. Веса отдельных SKU не подбираются; групповой рецепт выбран по OOF и потому не является независимым доказательством скрытой точности.', '',
        '## Оставшиеся ограничения и следующие полезные действия', '',
        '- Нулевые ответы, очень большие объёмы и часть кормов остаются трудными сегментами. MAE в логарифмах оценивает условный центр и не гарантирует совпадение суммарного объёма: простое умножение всех прогнозов ради выручки может ухудшить главный критерий.',
        '- Сети представлены всего 18 проверочными парами. Не вводить отдельную агрессивную калибровку под такой малый сегмент.',
        '- Лучшее новое свидетельство — отдельная порция размеченных новых постановок или официальный скрытый тест. Не подгонять ручные коэффициенты под конкретные проверочные ответы.',
        '- Если появятся продажи, остатки, промо, цены на дату и повторные постановки, использовать их для отделения спроса от размера отгрузки. Сейчас таких данных нет.',
        '- В плане проверять чувствительность рейтинга и минимальную партию заново после каждой смены модели. Прежние 94 чувствительные пары относились к старому прогнозу.', '',
        '## Крупнейшие оставшиеся промахи', '', '| Пара | Факт | Прежний прогноз | Новый прогноз | Ошибка после |', '|---|---:|---:|---:|---:|']
    for r in frame.nlargest(10, 'log_error').itertuples():
        lines.append(f'| {r.outlet_id}/{r.sku_id} | {r.actual:g} | {r.catboost_compact:.2f} | {r.prediction:.2f} | {r.log_error:.3f} |')
    lines += ['', 'Полные разрезы, в том числе ухудшившиеся SKU, — error_segments_before_after.csv. Все 2000 пар с разницей ошибок — error_pairs_before_after.csv. Размерные сегменты определены по факту только для анализа, не используются при прогнозе.']
    (output / 'error_analysis.md').write_text('\n'.join(lines)+'\n')
