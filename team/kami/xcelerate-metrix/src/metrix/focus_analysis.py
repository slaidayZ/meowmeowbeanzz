"""Rebuild focused diagnostics from the actual OOF predictions of the current run."""
import numpy as np
import pandas as pd
from metrix.evaluation import regression_metrics

FOCUS_GROUPS = ['Корма для животных', 'Шоколад плиточный']


def write_focus_report(oof, features, skus, output):
    output.mkdir(parents=True, exist_ok=True)
    rows=[]
    for dimension in ['group','sku_id']:
        for value, part in oof[oof.group.isin(FOCUS_GROUPS)].groupby(dimension):
            before=regression_metrics(part.actual,part.catboost_collaborative)
            after=regression_metrics(part.actual,part.prediction)
            rows.append({'dimension':dimension,'segment':value,'n_pairs':len(part),'zero_actual':int(part.actual.eq(0).sum()),
                         'before_log_mae':before['log_mae'],'after_log_mae':after['log_mae'],
                         'change':after['log_mae']-before['log_mae'],
                         'before_wape':before['wape'],'after_wape':after['wape'],
                         'actual_total':after['actual_total'],'predicted_total':after['predicted_total']})
    segments=pd.DataFrame(rows)
    segments.to_csv(output/'groups_and_skus.csv',index=False,float_format='%.12g')
    frame=oof[oof.group.isin(FOCUS_GROUPS)].copy()
    frame=frame.merge(skus[['sku_id','name']],on='sku_id',validate='many_to_one').merge(features[[
        'outlet_id','sku_id','history_exposure_days','target_group_other_n_skus',
        'target_group_other_days_since_last_order','group_profile_support','group_affinity_median',
        'collaborative_affinity','peer_money_log_reference']],on=['outlet_id','sku_id'],validate='one_to_one')
    frame['previous_log_error']=np.abs(np.log1p(frame.actual)-np.log1p(frame.catboost_collaborative))
    frame['error_change']=frame.log_error-frame.previous_log_error
    frame.sort_values('log_error',ascending=False).to_csv(output/'all_800_pairs.csv',index=False,float_format='%.12g')
    frame['group_support']=pd.cut(frame.target_group_other_n_skus,[-1,0,1,3,100],labels=['0','1','2–3','4+'])
    frame['history']=np.where(frame.history_exposure_days<90,'<90 дней','90+ дней')
    context=[]
    for group,a in frame.groupby('group'):
        for dimension in ['group_support','history']:
            for value,b in a.groupby(dimension,observed=True):
                context.append({'group':group,'dimension':dimension,'segment':value,'n_pairs':len(b),
                                'before_log_mae':b.previous_log_error.mean(),'after_log_mae':b.log_error.mean()})
    pd.DataFrame(context).to_csv(output/'history_segments.csv',index=False,float_format='%.12g')
    before=regression_metrics(oof.actual,oof.catboost_collaborative);after=regression_metrics(oof.actual,oof.prediction)
    lines=['# Разбор кормов и шоколада','',
        f"Общая MAE(log1p): {before['log_mae']:.6f} → {after['log_mae']:.6f} ({(1-after['log_mae']/before['log_mae']):.2%} относительного улучшения). WAPE: {before['wape']:.2%} → {after['wape']:.2%}.",
        'Это небольшой дополнительный выигрыш после предыдущего шага 0.538674 → 0.507519. Ни количество ошибок, ни точность каждого товара не улучшаются автоматически на тот же процент.','',
        '| Группа | Пар | Нулей | Было | Стало |','|---|---:|---:|---:|---:|']
    for r in segments[segments.dimension.eq('group')].itertuples():
        lines.append(f'| {r.segment} | {r.n_pairs} | {r.zero_actual} | {r.before_log_mae:.6f} | {r.after_log_mae:.6f} |')
    lines += ['','## Что показали данные','',
        '- Корма: самая высокая прежняя ошибка у S39 (премиум) и S36 (влажный корм для собак). У S39 12 нулей из 65 ответов. Внутри группы одновременно есть влажный/сухой корм, лакомства и наполнитель; суммарный оборот группы не определяет успех каждого SKU.',
        '- Шоколад: основные слабые товары S14 (премиум) и S16 (пористый). У S14 7 нулей из 49 ответов. Хорошие продажи соседних товаров не исключают отказа именно от премиального SKU.',
        '- Недостаток истории объясняет не все промахи. У кормов прежняя ошибка при 2–3 других SKU группы была около 0.750 против 0.594 при отсутствии других SKU. Это разные по составу сегменты, а не причинный эффект ширины ассортимента.',
        '- У недавно открытых точек шоколад предсказывался хуже: 0.605 против 0.539 у давно работающих. В каждой группе новых точек всего 60 пар, поэтому отдельные агрессивные коэффициенты ненадёжны.','',
        '## Проверенные гипотезы','',
        '- Подробные признаки отдельных других товаров: отдельно не дали общего выигрыша, но оказались полезны в ансамбле.',
        '- Отдельные модели по группам: слабее общей. По 400 ответов на группу недостаточно для столь же устойчивого обучения взаимодействий.',
        '- Дополнительная модель на 37471 исторической паре: проверена; выбранный ансамбль без неё проще и устойчивее по шоколаду на втором разбиении.',
        '- Более мелкие деревья, другой исторический ориентир, увеличенный вес двух групп: устойчивого выигрыша по обеим группам не дали.',
        '- Отдельный классификатор нулевого ответа + условные положительные квантили: 0.511850 общей ошибки, хуже предыдущей версии. Этот вариант не принят.',
        '- Принят ансамбль с равными весами: прежний CatBoost MAE / CatBoost MAE с историей отдельных других SKU / CatBoost Huber(delta=0.5). Все три учат поправку к тому же историческому ориентиру. Сначала каждый лог-прогноз ограничивается снизу нулём, затем они усредняются. Веса отдельных групп и SKU не подгоняются.','',
        '## Устойчивость и честные ограничения','',
        'Основное разбиение: 0.507519 → 0.505196. Другое разбиение точек: 0.507966 → 0.503213. По шоколаду: 0.549188 → 0.544786 и 0.546528 → 0.545107; по кормам: 0.657599 → 0.655510 и 0.660350 → 0.659318.',
        'Оба разбиения используют те же 2000 ответов. После сравнения нескольких гипотез это проверка устойчивости, не независимый финальный тест. Ориентировочный 95% бутстрэп-интервал разницы на основном разбиении: [-0.00525; 0.00053]; он включает отсутствие выигрыша и не учитывает выбор модели. Убедительного доказательства большого улучшения нет.',
        'У кормов WAPE вырос с 67.10% до 67.85%, хотя MAE(log1p) немного снизилась. Для S36 MAE выросла с 0.7349 до 0.7532; для S14 — с 0.6860 до 0.6878, S16 — с 0.6410 до 0.6424. Эти ключевые трудные товары не исправлены. Приоритет новой версии — главная метрика кейса, а не доказанный рост расчётной выручки.',
        'Часть SKU может стать хуже, хотя средняя ошибка двух групп уменьшилась. Нулевой спрос отдельной новой постановки по одной истории отгрузок часто неразличим; точную причину таких исходов данные не раскрывают.','',
        '## По каждому товару','',
        '| SKU | Товар | Пар | Нулей | Было | Стало | Изменение |','|---|---|---:|---:|---:|---:|---:|']
    names=skus.set_index('sku_id')['name']
    for r in segments[segments.dimension.eq('sku_id')].itertuples():
        lines.append(f'| {r.segment} | {names[r.segment]} | {r.n_pairs} | {r.zero_actual} | {r.before_log_mae:.4f} | {r.after_log_mae:.4f} | {r.change:+.4f} |')
    for group,a in frame.groupby('group'):
        lines += ['',f'## Крупнейшие оставшиеся промахи: {group}','','| Пара | Факт | Было | Стало | История, дней | Других SKU группы |','|---|---:|---:|---:|---:|---:|']
        for r in a.nlargest(8,'log_error').itertuples():
            lines.append(f'| {r.outlet_id}/{r.sku_id} | {r.actual:g} | {r.catboost_collaborative:.2f} | {r.prediction:.2f} | {r.history_exposure_days} | {r.target_group_other_n_skus} |')
    lines += ['','## Практические рекомендации','',
        '1. Для S39 и S14 в плане смотреть риск минимальной партии и историю именно сопоставимых товаров; не обнулять весь премиальный ассортимент по нескольким провалам.',
        '2. Для S36/S35 проверять недооценённые крупные объёмы и устойчивость рейтинга, но не умножать все прогнозы группы на коэффициент ради совпадения суммы.',
        '3. При появлении новых ответов в первую очередь проверить корма, премиальный и пористый шоколад, сохранив отдельную выборку для финальной оценки.',
        '4. Зафиксировать этот небольшой выигрыш как рабочую гипотезу. Дополнительные подгонки тех же ответов повышают риск переобучения; скрытая проверка может не подтвердить улучшение.','',
        'Файлы: groups_and_skus.csv — разрезы; all_800_pairs.csv — все пары и признаки контекста; history_segments.csv — длина/ширина истории; stability.json — оба разбиения; hypothesis_comparison.csv — все проверенные модели.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
