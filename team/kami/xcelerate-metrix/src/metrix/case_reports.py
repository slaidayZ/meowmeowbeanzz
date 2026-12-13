"""Материалы по критериям кейса: понятные рекомендации, руководители и контроль сдачи."""
import hashlib
import json
import re
import numpy as np
import pandas as pd


def validate_submission(config):
    paths=config['paths'];raw=paths['data_dir'];out=paths['submission_dir']
    cats=pd.read_csv(out/'categories.csv');forecast=pd.read_csv(out/'forecast.csv');plan=pd.read_csv(out/'plan.csv')
    outlets=pd.read_csv(raw/'outlets.csv');skus=pd.read_csv(raw/'skus.csv');test=pd.read_csv(raw/'test_pairs.csv')
    keys=['outlet_id','sku_id']
    for name,table,columns in [('categories',cats,keys+['category']),('forecast',forecast,keys+['units_per_month']),
        ('plan',plan,['rep_id',*keys,'action','units','amount_kzt','kg'])]:
        if not set(columns).issubset(table):raise ValueError(f'{name}: нет обязательных колонок.')
        if table[keys].isna().any().any() or table.duplicated(keys).any():raise ValueError(f'{name}: пустые/повторные ключи.')
        if not table.outlet_id.isin(outlets.outlet_id).all() or not table.sku_id.isin(skus.sku_id).all():raise ValueError(f'{name}: неизвестные ключи.')
    expected=pd.MultiIndex.from_product([outlets.outlet_id,skus.sku_id],names=keys)
    all_candidates=pd.read_csv(paths['reports_dir']/'delivery/all_new_pair_forecasts.csv')
    forbidden=pd.concat([pd.read_csv(raw/name,usecols=keys) for name in ['shipments.csv','val_pairs.csv']]).drop_duplicates()
    permitted=expected[~expected.isin(pd.MultiIndex.from_frame(forbidden))]
    candidate_keys=pd.MultiIndex.from_frame(all_candidates[keys])
    if len(all_candidates)!=len(permitted) or candidate_keys.has_duplicates or not permitted.isin(candidate_keys).all():raise ValueError('Модель не оценила полный пул допустимых новых пар.')
    if len(cats)!=len(expected) or not expected.isin(pd.MultiIndex.from_frame(cats[keys])).all():raise ValueError('Не все пары получили категорию.')
    tagged=cats.merge(outlets[['outlet_id','is_key_account']],on='outlet_id',validate='many_to_one')
    if not tagged.category.eq('KA').equals(tagged.is_key_account.eq(1)):raise ValueError('Нарушена категория KA.')
    counts=tagged[tagged.is_key_account.eq(0)].groupby('sku_id').category.nunique()
    if not counts.between(3,6).all():raise ValueError('Не 3–6 категорий SKU.')
    if len(forecast)!=len(test) or not pd.MultiIndex.from_frame(test[keys]).isin(pd.MultiIndex.from_frame(forecast[keys])).all():raise ValueError('Прогноз не покрывает test.')
    if not np.isfinite(forecast.units_per_month).all() or forecast.units_per_month.lt(0).any():raise ValueError('Плохие значения прогноза.')
    if not plan.action.isin(['current','new','do_not_sell']).all():raise ValueError('Неизвестное действие.')
    if not np.isfinite(plan[['units','amount_kzt','kg']]).all().all() or plan[['units','amount_kzt','kg']].lt(0).any().any():raise ValueError('Плохие значения плана.')
    if not plan.rep_id.eq(plan.outlet_id.map(outlets.set_index('outlet_id').rep_id)).all():raise ValueError('Чужой ТП.')
    new=plan[plan.action.eq('new')]
    if new.groupby('rep_id').size().gt(config['max_new_per_rep']).any():raise ValueError('Больше 15 новых постановок.')
    new_keys=pd.MultiIndex.from_frame(new[keys])
    for file in ['shipments.csv','val_pairs.csv']:
        forbidden=pd.read_csv(raw/file,usecols=keys)
        if new_keys.isin(pd.MultiIndex.from_frame(forbidden)).any():raise ValueError('В новых постановках есть прошлые документы/val.')
    enriched=plan.merge(skus[['sku_id','price_kzt','weight_kg']],on='sku_id',validate='many_to_one')
    if not np.allclose(enriched.amount_kzt,(enriched.units*enriched.price_kzt).round(),atol=1e-6,rtol=0):raise ValueError('Несогласованная сумма плана.')
    if not np.allclose(enriched.kg,(enriched.units*enriched.weight_kg).round(2),atol=1e-6,rtol=0):raise ValueError('Несогласованный вес плана.')
    if not plan.loc[plan.action.eq('do_not_sell'),['units','amount_kzt','kg']].eq(0).all().all():raise ValueError('Ненулевой объём запрета.')
    if 'reason' not in plan or plan.reason.isna().any() or plan.reason.str.strip().eq('').any():raise ValueError('Не у всех строк есть объяснение.')
    method=(out/'method.md').read_text()
    if sorted(int(i) for i in re.findall(r'^(\d+)\. \*\*',method,re.M))!=list(range(1,11)):raise ValueError('Нет 10 пунктов method.md.')
    return {'passed':True,'all_pairs_scored':len(expected),'eligible_new_pairs_scored':len(all_candidates),'forecast_pairs':len(forecast),'category_pairs':len(cats),'plan_rows':len(plan),'new_pairs':len(new),
        'max_new_per_rep':int(new.groupby('rep_id').size().max()),'category_counts':counts.value_counts().to_dict(),
        'checks':['schemas and exact key coverage','entire eligible candidate pool scored','finite nonnegative numbers','3–6 categories + KA','owner and 15 cap',
                  'raw-document and val exclusions','amount/weight rounding','nonempty reasons','10 method sections'],
        'method_words':len(method.split()),'submission_sha256':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['forecast.csv','categories.csv','plan.csv','method.md']}}


def write_method(config):
    p=config['paths'];models=json.loads((p['reports_dir']/'models/summary.json').read_text());audit=json.loads((p['reports_dir']/'case_validation/summary.json').read_text())
    model=models['metrics'][models['selected_method']];base=models['metrics']['starter']
    current=pd.read_csv(p['reports_dir']/'models/metrics_by_segment.csv');baseline=pd.read_csv(p['reports_dir']/'baseline/metrics_by_segment.csv')
    segments=current.merge(baseline[['dimension','segment','log_mae']],on=['dimension','segment'],suffixes=('','_base'),validate='one_to_one')
    def text_for(dim):
        return '; '.join(f'{dict(established="давние", recently_opened="новые").get(r.segment,r.segment)}: {r.log_mae:.3f}/{r.log_mae_base:.3f}' for r in segments[segments.dimension.eq(dim)].itertuples())
    examples=pd.read_csv(p['reports_dir']/'delivery/category_examples.csv')
    labels={'P1':'низкий','P2':'умеренный','P3':'высокий','P4':'очень высокий','KA':'ключевой клиент'}
    portraits='; '.join(f'{r.category} {labels[r.category]}: {r.min_forecast:.1f}–{r.max_forecast:.1f} шт., {r.example_outlet}' for r in examples.itertuples())
    comparison='; '.join(f'{r["n_categories"]}: {r["log_mae"]:.3f}' for r in audit['categories_held_out'])
    high=next(r for r in audit['risk_rules'] if r['rule']=='do_not_sell_at_70pct')
    pauses=audit['existing_pause_backtest'];nflag=sum(r['flagged_pairs'] for r in pauses);reordered=sum(r['flagged_reordered_in_60d'] for r in pauses)
    worst=pd.read_csv(p['reports_dir']/'models/largest_errors.csv')
    errors='; '.join(f'{r.outlet_id}/{r.sku_id}: {r.actual:g}/{r.prediction:.1f}' for r in worst.itertuples())
    text=f'''# Метод решения metrix

1. **Метод.** Ансамбль CatBoost и XGBoost с линейным и нелинейным переносом 40 товаров по 37471 исторической паре. CatBoost учит поправку к переносу; кормам — отдельная смесь прогноза, нуля и положительных квантилей. Сочетания в log1p, отрицательные прогнозы ограничены нулём. Цель — средний месяц января–февраля 2027 после декабрьской постановки.
2. **Данные.** Удалены 2854 дубля, 753 нулевые строки отложены, 4923 расхождения помечены без выдуманного исправления. Возвраты сохранены. {len(models['feature_columns'])} входа ансамбля: справочники, другие товары точки, ритм/динамика, возраст, робастные ориентиры и скрытые предпочтения. Целевой SKU исключён из профилей точки, будущие ответы — из признаков.
3. **Категории.** Четыре уровня по квартилям потенциала каждого SKU, плюс KA. Пример S01 (диапазоны округлены): {portraits}. Вложенная проверка 3/4/5 уровней: {comparison}. Медианы обучаются на других точках. Это локальная оценка переноса категорий, не официальный S2.
4. **Ошибка.** MAE(log1p) {model['log_mae']:.3f}/{base['log_mae']:.3f}, WAPE {model['wape']:.1%}/{base['wape']:.1%} (наша/база). Группы: {text_for('group')}. Типы: {text_for('type')}. Возраст: {text_for('outlet_age_group')}. Пять частей по будущим ответам торговых точек, фиксированный seed; выбор моделей на этих же ответах не заменяет скрытый тест.
5. **Перекос выбора.** Старт по стоящему ассортименту завышает сумму в {base['prediction_to_actual']:.2f} раза. Калибровка снижает MAE до {models['metrics']['group_calibration']['log_mae']:.3f}, обучение на разрешённых ответах новых постановок — до {model['log_mae']:.3f}. Причинное смещение полностью устранённым не считаем.
6. **Новые точки.** Нормируем историю на доступные дни, используем тип/район/площадь, сохраняем неизвестное как пропуск. Отдельная проверка новых точек приведена выше; отсутствие отгрузки не равно нулевому спросу.
7. **Не продавать.** Стоящий SKU: пауза >max(70 дней, 3 обычных интервала), требуется проверить остатки. На двух исторических срезах {reordered}/{nflag} помеченных пар снова отгружались за следующие 60 дней. Новые: риск слабой партии ≥70%; из {high['flagged_pairs']} помеченных проверочных пар {high['flagged_but_viable']} фактически реализовали бы min_pack за два месяца. Риск проверен вложенно, без внешних ответов при калибровке; ошибки правила сохраняем явно.
8. **Промахи.** Три худшие пары, факт/прогноз: {errors}. Нулевой исход отдельной постановки и редкие большие объёмы из соседних отгрузок определяются плохо. Это возможное объяснение, не установленная причина. По сетям всего 18 ответов.
9. **Простое и сложное.** Старт {base['log_mae']:.3f}, компактный CatBoost {models['metrics']['catboost_compact']['log_mae']:.3f}, ансамбль {model['log_mae']:.3f}. Исторический перенос принят; ARIMA не принята. Код воспроизводим; S2/S3 без скрытых потенциалов не заявляем.
10. **Каждый месяц.** Обновить DATA и срез в config.json, выполнить python run.py --stage all. Для каждого ТП — текущий ассортимент, максимум 15 новых пар и список проверки. Все допустимые пары ранжируем по ожидаемой выручке со штрафом слабой партии и риском ≤25%. Месячные units не равны первому заказу; пилот выделен отдельно. Суммы — модельная выручка, не прибыль или доказанный прирост. Руководителю — сводка, главные постановки и риски в reports/case_readiness/.
'''
    (p['submission_dir']/'method.md').write_text(text)


def run_case_reports(config):
    p=config['paths'];output=p['reports_dir']/'case_readiness';output.mkdir(parents=True,exist_ok=True)
    plan=pd.read_csv(p['submission_dir']/'plan.csv');new=plan[plan.action.eq('new')].copy()
    candidate=pd.read_csv(p['reports_dir']/'delivery/new_candidates.csv.gz')
    columns=['outlet_id','sku_id','name','group','type','district','is_key_account','min_pack','units_per_month','expected_units','risk_bad_pack','expected_utility_kzt']
    cards=new.merge(candidate[columns],on=['outlet_id','sku_id'],validate='one_to_one')
    features=pd.read_csv(p['features_dir']/'pair_features.csv.gz',usecols=['outlet_id','sku_id','history_exposure_days','target_group_other_n_skus','target_group_other_days_since_last_order','target_group_other_gross_units_all','target_group_other_trusted_units_all'])
    cards=cards.merge(features,on=['outlet_id','sku_id'],validate='one_to_one')
    stability=pd.read_csv(p['reports_dir']/'stress_test/original_stability.csv')
    cards=cards.merge(stability[['outlet_id','sku_id','selected_scenarios','worst_empirical_risk']],on=['outlet_id','sku_id'],validate='one_to_one')
    review=pd.read_csv(p['reports_dir']/'pair_review/pair_decisions.csv')
    cards=cards.merge(review[['outlet_id','sku_id','decision','review_issue']],on=['outlet_id','sku_id'],how='left',validate='one_to_one')
    cards['decision']=cards.decision.fillna('keep');cards['review_issue']=cards.review_issue.fillna('')
    cards['suggested_initial_pilot_units']=np.where(cards.decision.eq('pilot_and_verify'),cards.min_pack,np.nan)
    cards['monthly_units_are_not_first_order']=True
    why=[]
    for r in cards.itertuples():
        age=f'История {r.history_exposure_days:g} дней'
        available=f'других товаров группы: {r.target_group_other_n_skus:g}'
        recency='отгрузок группы нет' if pd.isna(r.target_group_other_days_since_last_order) else f'последняя отгрузка группы {r.target_group_other_days_since_last_order:g} дн. назад'
        why.append(f'{age}; {available}; {recency}. Медиана {r.units_per_month:.1f} шт./мес., минимальная партия {r.min_pack:g} шт. Риск слабой партии {r.risk_bad_pack:.1%} — модельная оценка, не гарантия.')
    cards['explanation']=why
    reps=pd.read_csv(p['data_dir']/'reps.csv')
    cards=cards.merge(reps,on='rep_id',validate='many_to_one')
    cards['ranking_sensitive']=cards.selected_scenarios.lt(9)
    cards['needs_manual_review']=cards.decision.ne('keep')
    cards['pets_amount_kzt']=cards.amount_kzt.where(cards.group.eq('Корма для животных'),0)
    cards['network_amount_kzt']=cards.amount_kzt.where(cards.is_key_account.eq(1),0)
    cards.to_csv(output/'recommendation_cards.csv',index=False,float_format='%.12g')
    supervisor=cards.groupby('supervisor_id').agg(new_pairs=('sku_id','size'),expected_revenue_kzt=('amount_kzt','sum'),
        expected_units=('units','sum'),expected_kg=('kg','sum'),pilot_pairs=('decision',lambda x:int(x.eq('pilot_and_verify').sum())),
        proposed_swaps=('decision',lambda x:int(x.eq('propose_swap').sum())),sensitive_pairs=('ranking_sensitive','sum'),
        pets_revenue_kzt=('pets_amount_kzt','sum'),networks_revenue_kzt=('network_amount_kzt','sum'))
    supervisor['pets_revenue_share']=supervisor.pets_revenue_kzt/supervisor.expected_revenue_kzt
    supervisor['networks_revenue_share']=supervisor.networks_revenue_kzt/supervisor.expected_revenue_kzt
    supervisor.to_csv(output/'supervisor_risks.csv',float_format='%.12g')
    top=cards.sort_values(['expected_utility_kzt','outlet_id','sku_id'],ascending=[False,True,True]).groupby('supervisor_id',sort=False).head(5)
    top.to_csv(output/'supervisor_top_placements.csv',index=False,float_format='%.12g')
    pairs=plan.merge(reps,on='rep_id',validate='many_to_one').groupby(['supervisor_id','rep_id','rep_name','action'],as_index=False).agg(rows=('sku_id','size'),units=('units','sum'),amount_kzt=('amount_kzt','sum'),kg=('kg','sum'))
    pairs.to_csv(output/'all_actions_by_supervisor.csv',index=False,float_format='%.12g')
    checks=validate_submission(config)
    (output/'submission_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    audit=json.loads((p['reports_dir']/'case_validation/summary.json').read_text())
    low=pd.read_csv(p['reports_dir']/'case_validation/new_pair_risk_validation.csv')
    low=low[low.risk_bad_pack_nested.le(.25)]
    unrestricted=candidate[candidate.expected_utility_kzt.gt(0)].sort_values(['expected_utility_kzt','outlet_id','sku_id'],ascending=[False,True,True]).groupby('rep_id',sort=False).head(config['max_new_per_rep'])
    same_top=set(map(tuple,unrestricted[['outlet_id','sku_id']].to_numpy()))==set(map(tuple,cards[['outlet_id','sku_id']].to_numpy()))
    plan_risk={'plan_pairs':len(cards),'mean_estimated_weak_pack_risk':float(cards.risk_bad_pack.mean()),
        'estimated_weak_pairs':float(cards.risk_bad_pack.sum()),'maximum_estimated_pair_risk':float(cards.risk_bad_pack.max()),
        'validation_low_risk_pairs':len(low),'validation_low_risk_actually_weak':int(low.actually_weak_pack.sum()),
        'validation_low_risk_actual_weak_share':float(low.actually_weak_pack.mean()),
        'risk_cap_changes_current_top15':not same_top,
        'note':'Model-estimated plan risk is not an observed failure rate. Low-risk validation and selected top-15 have different populations; rare network risks are weakly supported.'}
    (output/'plan_risk_summary.json').write_text(json.dumps(plan_risk,ensure_ascii=False,indent=2)+'\n')
    summary={'plan_risk':plan_risk,'new_cards':len(cards),'pilot_pairs':int(cards.decision.eq('pilot_and_verify').sum()),'proposed_swaps':int(cards.decision.eq('propose_swap').sum()),
        'sensitive_pairs':int(cards.ranking_sensitive.sum()),'supervisors':len(supervisor),'models_selected':json.loads((p['reports_dir']/'models/summary.json').read_text())['selected_method'],
        'submission_checks_passed':True,'presentation_deferred':True,'deadline_and_channel_missing_in_brief':True,
        'official_S2_S3_unavailable':True,'risk_and_category_audits':audit,'submission_sha256':checks['submission_sha256']}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    write_audit_readme(config,audit)
    lines=['# Готовность решения по кейсу metrix','',
        '## Обязательная часть','',
        f'- Проверены четыре файла сдачи: {checks["category_pairs"]} категорий, {checks["forecast_pairs"]} прогнозов, {checks["new_pairs"]} новых постановок. Схемы, владельцы, лимит, история/val, числа, суммы и килограммы согласованы.',
        '- Полный расчёт — одной командой, без сетевых источников при запуске. Воспроизводимость проверяется scripts/verify_reproducibility.py.',
        '- method.md содержит все 10 пунктов шаблона и численные результаты проверок.','',
        '## Что добавлено по критериям жюри','',
        '- Проверка правила «не продавать»: временной тест пауз на двух исторических срезах и вложенная проверка риска новых постановок.',
        '- Сравнение 3/4/5 категорий с отложенными центрами и отдельным указанием ограничений локального S2.',
        '- Стабильность категорий при исключении ноября на одинаковом составе точек и замороженной модели.',
        f'- Для всех {len(cards)} новых постановок — фактический контекст рекомендации, объём, партия, риск и результат стрессов. Пилотов {summary["pilot_pairs"]}, предложений замены {summary["proposed_swaps"]}; автоматических ручных замен в основном плане нет.',
        f'- Для {len(supervisor)} руководителей — общие объёмы/₸/кг, главные постановки, концентрация на сетях и кормах, пилоты и чувствительные пары.','',
        '## Риск партии','',
        f'Модельная средняя вероятность слабой партии в плане: {plan_risk["mean_estimated_weak_pack_risk"]:.2%}, или {plan_risk["estimated_weak_pairs"]:.2f} ожидаемых случаев на {len(cards)} пар. Это не измеренная доля фактических провалов.',
        f'На вложенной проверке среди {len(low)} пар с риском ≤25% слабыми оказались {int(low.actually_weak_pack.sum())} ({low.actually_weak_pack.mean():.1%}). Это другой состав пар, не фактический результат плана. Без ограничения риска текущие топ-15 {"совпадают" if same_top else "отличаются"}.',
        'У сетей мало ответов. Ноль слабых исходов в конечном наборе исторических вариантов не означает нулевую вероятность провала.','',
        '## Файлы','',
        '- plan_risk_summary.json — оценка риска плана рядом с результатом на проверочных парах.',
        '- recommendation_cards.csv — объяснения 450 постановок и отдельный размер пробной партии.',
        '- supervisor_risks.csv — сводка новых постановок и рисков руководителям.',
        '- supervisor_top_placements.csv — пять основных постановок каждого руководителя.',
        '- all_actions_by_supervisor.csv — текущий ассортимент, новое и «не продавать» по ТП.',
        '- submission_checks.json — независимые формальные проверки и контрольные суммы.',
        '- ../case_validation/README.md — результаты проверки запретов и категорий.','',
        '## Что остаётся перед фактической сдачей','',
        '1. Презентация на 5 минут — отложена по решению команды.',
        '2. Уточнить срок, канал отправки и доступность официального оценщика: эти поля в выданном тексте оставлены шаблонами.',
        '3. Перед отправкой выполнить полный воспроизводимый запуск и собрать архив. Ничего организаторам автоматически не отправляется.',
        '4. Лидерборд допускает три отправки. Проверочные ответы использовались для выбора модели; итог скрытого теста неизвестен.','',
        'Точность модели не является доказанным ростом выручки. Данные — отгрузки, не остатки или продажи с полки.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print(f'Материалы кейса: {len(cards)} объяснений, {len(supervisor)} сводок руководителям; проверки сдачи пройдены.',flush=True)
    return 0


def write_audit_readme(config,audit):
    output=config['paths']['reports_dir']/'case_validation'
    lines=['# Проверка правил и категорий по требованиям кейса','',
        '## Новые пары: не отсекаем ли хорошие постановки','',
        'Слабая партия: 2 × фактический месячный объём < min_pack. «Положительный объём» и «достаточный объём партии» — разные условия. Для каждой внешней части распределение ошибок получено из двух внутренних частей, обученных без внешних ответов.','',
        '| Правило | Помечено | Действительно слабая партия | Ошибочно отсечено жизнеспособных | Положительных среди помеченных |','|---|---:|---:|---:|---:|']
    for r in audit['risk_rules']:
        lines.append(f'| {r["rule"]} | {r["flagged_pairs"]} | {r["flagged_actually_weak"]} | {r["flagged_but_viable"]} | {r["flagged_with_positive_units"]} |')
    lines += ['', 'Порог 25% ограничивает пул выбора, 70% формирует короткий список do_not_sell. Это ранее зафиксированные правила, не подобранные по этой проверке. Ошибочные исключения не скрыты. Новые постановки в plan выбираются максимум по 15 на ТП из допустимого пула, поэтому эти числа не равны потерям фактического плана. Калибровка по диапазонам и группам — risk_calibration.csv и risk_rules_by_segment.csv.','',
        '## Уже стоящий товар: не ошибается ли правило паузы','',
        '| Срез | Пар с историей | Помечено | Снова отгружались за 60 дней | Доля ложных тревог |','|---|---:|---:|---:|---:|']
    for r in audit['existing_pause_backtest']:
        lines.append(f'| {r["cutoff"]} | {r["known_pairs"]} | {r["flagged_pairs"]} | {r["flagged_reordered_in_60d"]} | {r["flagged_reorder_rate"]:.1%} |')
    lines += ['', 'Тест видит отгрузки, а не остатки/потребительские продажи. Возобновление отгрузок — наблюдаемая ложная тревога сигнала, а отсутствие отгрузки ещё не доказывает отсутствие спроса. В плане для таких строк указана проверка остатков, а не утверждение о нулевом спросе.','',
        '## Категории: 3, 4 или 5','',
        '| Категорий, кроме KA | MAE(log1p) на отложенных точках | Пар без обучающего центра, использована медиана SKU |','|---|---:|---:|']
    for r in audit['categories_held_out']:
        lines.append(f'| {r["n_categories"]} | {r["log_mae"]:.6f} | {r["zero_support_fallbacks"]} |')
    lines += ['', 'Границы определены по внутренним прогнозам, медианы ответа категории — только на внешней обучающей части. Это проверка переноса описания категории при малом числе известных ответов. Официальный S2 использует скрытый потенциал всей категории и недоступен. Поэтому эта оценка и прежний oracle-style proxy не являются его точным воспроизведением. Четыре категории оставлены как простое объяснимое правило, а не объявлены математическим оптимумом.','',
        '## Устойчивость без последнего месяца','']
    s=audit['category_history_sensitivity']
    lines += [f'Сравнены {s["compared_outlets"]} точек, уже открытых к {s["old_history_end"]}; исключено {s["excluded_later_opened_outlets"]} более поздних точек. У {s["ordinary_changed_pairs"]} из {s["ordinary_pairs"]} несетевых пар ({s["ordinary_changed_share"]:.1%}) категория изменилась.',
        'Модель зафиксирована, пересчитаны только признаки и квартильные границы на одинаковом составе точек. Это проверка чувствительности к ноябрьской истории, не историческое обучение октябрьской модели: CatBoost обучен на доступных ответах январско-февральских постановок.',
        'Изменение категории может отражать новые отгрузки, давность, нормировку истории, факторизацию и сдвиг границы. Переход через квартиль сам по себе не доказывает изменение истинного спроса. Матрица переходов и разрезы — category_transition_matrix.csv и category_without_november_by_group.csv.','',
        'Проверки не меняют прогнозную модель, риск-пороги или основной план автоматически. Все ответы доступны только для известных val-пар, а не для скрытых потенциалов.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
