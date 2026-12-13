"""Чувствительность новых постановок к заданным шокам объёма, без переобучения."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd


KEYS = ["outlet_id", "sku_id"]
SCENARIOS = [
    ("base", "Без снижения", 1., 1., 1.),
    ("all_20", "Все объёмы −20%", .8, 1., 1.),
    ("all_30", "Все объёмы −30%", .7, 1., 1.),
    ("networks_20", "Только сети −20%", 1., .8, 1.),
    ("networks_30", "Только сети −30%", 1., .7, 1.),
    ("pets_20", "Только корма −20%", 1., 1., .8),
    ("pets_30", "Только корма −30%", 1., 1., .7),
    ("networks_pets_20", "Сети и корма −20% каждый", 1., .8, .8),
    ("networks_pets_30", "Сети и корма −30% каждый", 1., .7, .7),
]


def scenario_scales(candidates, global_factor, network_factor, pet_factor):
    return (np.full(len(candidates), global_factor)
            * np.where(candidates["is_key_account"].eq(1), network_factor, 1.)
            * np.where(candidates["group"].eq("Корма для животных"), pet_factor, 1.))


def run_stress_test(config):
    paths = config["paths"]
    output = paths["reports_dir"] / "stress_test"
    output.mkdir(parents=True, exist_ok=True)
    source_files = [paths["submission_dir"] / name for name in
                    ["categories.csv", "forecast.csv", "plan.csv", "method.md"]]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    backup = output / "baseline_submission"
    backup.mkdir(exist_ok=True)
    for path in source_files:
        shutil.copyfile(path, backup / path.name)

    candidates = pd.read_csv(paths["reports_dir"] / "delivery/new_candidates.csv.gz").reset_index(drop=True)
    original = pd.read_csv(paths["submission_dir"] / "plan.csv")
    original = original.loc[original.action.eq("new")].copy()
    original_keys = pd.MultiIndex.from_frame(original[KEYS])
    candidate_keys = pd.MultiIndex.from_frame(candidates[KEYS])
    if candidates.duplicated(KEYS).any() or not original_keys.isin(candidate_keys).all():
        raise ValueError("Исходные постановки не покрыты уникальными кандидатами.")
    oof = pd.read_csv(paths["reports_dir"] / "models/validation_predictions.csv")
    residuals = np.log1p(oof.actual) - np.log1p(oof.prediction)
    risk_limit = .25
    count = len(candidates)
    scales = {name: scenario_scales(candidates, global_, network, pets)
              for name, _, global_, network, pets in SCENARIOS}
    calculated = {name: {"risk": np.zeros(count), "units": np.zeros(count), "utility": np.zeros(count)}
                  for name, *_ in SCENARIOS}
    for group, subset in candidates.groupby("group", sort=True):
        errors = residuals.loc[oof.group.eq(group)].to_numpy()
        if not len(errors):
            raise ValueError(f"Нет проверочных ошибок группы {group}.")
        for offset in range(0, len(subset), 2000):
            chunk = subset.iloc[offset:offset + 2000]
            positions = chunk.index.to_numpy()
            quantities = np.maximum(0, np.expm1(np.log1p(chunk.units_per_month.to_numpy())[:, None] + errors[None, :]))
            packs = chunk.min_pack.to_numpy()[:, None]
            price = chunk.price_kzt.to_numpy()
            for name, *_ in SCENARIOS:
                multiplier = scales[name][positions]
                stressed = quantities * multiplier[:, None]
                bad = 2 * stressed < packs
                bad_rate = bad.mean(axis=1)
                calculated[name]["risk"][positions] = bad_rate
                calculated[name]["units"][positions] = stressed.mean(axis=1)
                calculated[name]["utility"][positions] = price * (
                    np.where(bad, 0, stressed).mean(axis=1) - chunk.min_pack.to_numpy() * bad_rate)

    summaries, rep_summaries, selected_tables, original_tables = [], [], [], []
    original_positions = candidate_keys.get_indexer(original_keys)
    stability = candidates.iloc[original_positions][[
        "rep_id", *KEYS, "name", "group", "type", "is_key_account", "min_pack", "price_kzt", "units_per_month"
    ]].reset_index(drop=True)
    stability["selected_scenarios"] = 0
    stability["worst_empirical_risk"] = 0.
    stability["lowest_expected_units"] = np.inf
    stability["lowest_model_median"] = np.inf
    original_set = set(original_keys)
    for name, label, *_ in SCENARIOS:
        scenario = candidates[["rep_id", *KEYS, "name", "type", "group", "is_key_account", "price_kzt", "min_pack"]].copy()
        values = calculated[name]
        scenario["expected_units"] = values["units"]
        scenario["empirical_risk"] = values["risk"]
        scenario["expected_utility_kzt"] = values["utility"]
        scenario["model_median_units"] = candidates.units_per_month * scales[name]
        scenario["expected_revenue_kzt"] = scenario.expected_units * scenario.price_kzt
        eligible = scenario.loc[(scenario.empirical_risk <= risk_limit) & (scenario.expected_utility_kzt > 0)]
        selected = (eligible.sort_values(["expected_utility_kzt", "outlet_id", "sku_id"], ascending=[False, True, True])
                    .groupby("rep_id", sort=False).head(config["max_new_per_rep"])).copy()
        selected_keys = pd.MultiIndex.from_frame(selected[KEYS])
        retained = len(original_set & set(selected_keys))
        if name == "base":
            if set(selected_keys) != original_set:
                raise ValueError("Базовый сценарий не воспроизводит исходные 450 постановок.")
            np.testing.assert_allclose(scenario.expected_units, candidates.expected_units, rtol=1e-9, atol=1e-8)
            np.testing.assert_allclose(scenario.expected_utility_kzt, candidates.expected_utility_kzt, rtol=1e-8, atol=1e-6)
            np.testing.assert_allclose(scenario.empirical_risk, candidates.risk_bad_pack, rtol=0, atol=1e-12)
        fixed = scenario.iloc[original_positions].copy()
        fixed["retained_after_reranking"] = original_keys.isin(selected_keys)
        fixed["scenario"] = name
        original_tables.append(fixed)
        selected["scenario"] = name
        selected["was_in_original_plan"] = selected_keys.isin(original_keys)
        selected_tables.append(selected)
        stability["selected_scenarios"] += fixed.retained_after_reranking.to_numpy().astype(int)
        stability["worst_empirical_risk"] = np.maximum(stability.worst_empirical_risk, fixed.empirical_risk.to_numpy())
        stability["lowest_expected_units"] = np.minimum(stability.lowest_expected_units, fixed.expected_units.to_numpy())
        stability["lowest_model_median"] = np.minimum(stability.lowest_model_median, fixed.model_median_units.to_numpy())
        summaries.append({
            "scenario": name, "description": label,
            "fixed_plan_expected_revenue_kzt": float(fixed.expected_revenue_kzt.sum()),
            "fixed_plan_expected_utility_kzt": float(fixed.expected_utility_kzt.sum()),
            "original_pairs_over_25pct_risk": int(fixed.empirical_risk.gt(risk_limit).sum()),
            "original_pairs_below_pack_on_mean": int((2 * fixed.expected_units < fixed.min_pack).sum()),
            "original_pairs_below_pack_on_median": int((2 * fixed.model_median_units < fixed.min_pack).sum()),
            "max_original_empirical_risk": float(fixed.empirical_risk.max()),
            "original_retained_after_reranking": retained,
            "original_replaced": len(original) - retained,
            "new_selected_count": len(selected),
            "reranked_expected_revenue_kzt": float(selected.expected_revenue_kzt.sum()),
            "reranked_expected_utility_kzt": float(selected.expected_utility_kzt.sum()),
            "selected_network_pairs": int(selected.is_key_account.sum()),
            "selected_pet_pairs": int(selected["group"].eq("Корма для животных").sum()),
        })
        for rep, part in fixed.groupby("rep_id", sort=True):
            rep_summaries.append({"scenario": name, "rep_id": rep, "original_count": len(part),
                                  "retained": int(part.retained_after_reranking.sum()),
                                  "over_25pct_risk": int(part.empirical_risk.gt(risk_limit).sum()),
                                  "expected_revenue_kzt": float(part.expected_revenue_kzt.sum())})
    stability["status"] = np.where(stability.worst_empirical_risk.gt(risk_limit), "review_pack_risk",
                                   np.where(stability.selected_scenarios.eq(len(SCENARIOS)), "retained_all_scenarios", "ranking_sensitive"))
    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(output / "scenario_summary.csv", index=False, float_format="%.12g")
    pd.DataFrame(rep_summaries).to_csv(output / "by_rep.csv", index=False, float_format="%.12g")
    pd.concat(selected_tables, ignore_index=True).to_csv(output / "reranked_new_recommendations.csv", index=False, float_format="%.12g")
    pd.concat(original_tables, ignore_index=True).to_csv(output / "original_plan_scenarios.csv", index=False, float_format="%.12g")
    stability.sort_values(["status", "selected_scenarios", "rep_id", "outlet_id", "sku_id"]).to_csv(
        output / "original_stability.csv", index=False, float_format="%.12g")
    stability.loc[stability.status.ne("retained_all_scenarios")].sort_values(
        ["selected_scenarios", "rep_id", "outlet_id", "sku_id"]).to_csv(
        output / "review_first.csv", index=False, float_format="%.12g")
    for source in source_files:
        if hashlib.sha256(source.read_bytes()).hexdigest() != before[source.name]:
            raise ValueError(f"Изменён исходный файл сдачи: {source.name}")
    report = {
        "original_new_pairs": len(original), "valid_candidates": count, "scenarios": summaries,
        "stable_in_all_scenarios": int(stability.selected_scenarios.eq(len(SCENARIOS)).sum()),
        "original_status_counts": stability.status.value_counts().to_dict(),
        "submission_sha256": before, "submission_unchanged": True,
        "assumptions": [
            "Scenarios are assumptions, not probabilities or independent accuracy measurements.",
            "Historical OOF residuals are reused by product group; this does not validate risks in rare networks.",
            "Combined segment shocks multiply: a pet SKU in a network has factor 0.49 in the joint 30% case.",
            "Uniform volume cuts tend to preserve revenue rankings; segment-specific scenarios test concentration.",
            "Utility uses the brief's minimum-pack penalty as a local proxy; hidden S3 cannot be calculated.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Устойчивость новых постановок", "",
             f"Проверены {len(original)} исходных постановок и повторный выбор из {count:,} допустимых пар. Модель не переобучалась; файлы сдачи не изменены. Копия исходных четырёх файлов — baseline_submission/.", "",
             "| Сценарий | Выручка исходного плана, млн ₸/мес. | Риск >25%, пар | Ниже партии по медиане, пар | Сохранились в топ-15 | Замены |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary_table.itertuples():
        lines.append(f"| {row.description} | {row.fixed_plan_expected_revenue_kzt/1e6:.2f} | {row.original_pairs_over_25pct_risk} | {row.original_pairs_below_pack_on_median} | {row.original_retained_after_reranking} / {len(original)} | {row.original_replaced} |")
    lines += ["", f"Во всех сценариях в топ-15 остаются **{report['stable_in_all_scenarios']} из {len(original)}** исходных пар.",
              "Это устойчивость заданного рейтинга, а не доказательство точного прогноза или фактической выручки.", "",
              "## Практический вывод", "",
              f"В {len(original) - report['stable_in_all_scenarios']} постановках меняется приоритет хотя бы в одном сценарии; список для первоочередной проверки — review_first.csv.",
              "Исходный план можно сохранить как рабочий вариант. Чувствительность места в топ-15 сама по себе не доказывает невыгодность постановки.",
              "Перед изменением плана важнее проверить спрос и условия поставки у чувствительных пар, особенно для сетей и кормов. Числа на сайте и файлы сдачи не заменены стрессовыми сценариями.", "",
              "## Как читать проверку", "",
              "Первый столбец выручки оценивает те же исходные 450 постановок после снижения объёмов. Сохранение в топ-15 — результат нового ранжирования всех кандидатов отдельно у каждого ТП.",
              "Риск означает долю сценариев из эмпирических OOF-ошибок группы, где за два месяца не реализуется одна минимальная партия. Среднее и медиана — разные проверки: достаточный средний объём не гарантирует реализацию партии.",
              "В совместном сценарии −30% для сетей и −30% для кормов множители применяются одновременно: корм в сети получает −51% (0,7 × 0,7). Это явно более суровый сценарий, а не общий спад на 30%.",
              "При равномерном спаде рейтинг может сохраняться почти автоматически: выручка большинства пар уменьшается в одинаковой пропорции. Сценарии по сегментам позволяют увидеть эту зависимость.", "",
              "## Ограничения", "",
              "Сценарии заданы для анализа чувствительности. Их вероятности неизвестны. Ошибки модели и переносимость распределения OOF-ошибок на сети остаются непроверенными; сетей в проверке всего 18 пар.",
              "Оценка не учитывает неизвестные остатки, маржу, маршруты, каннибализацию и общий лимит новых SKU внутри одной точки. Выручка не равна прибыли. Официальный S3 без скрытых потенциалов не рассчитывается.", "",
              "## Файлы", "",
              "- scenario_summary.csv — итог по сценариям и концентрация нового рейтинга.",
              "- by_rep.csv — изменения отдельно для каждого ТП.",
              "- original_stability.csv — статус каждой исходной рекомендации: сохранена везде, чувствительна к рейтингу или требует проверки партии.",
              "- review_first.csv — только исходные пары, чувствительные хотя бы к одному сценарию.",
              "- original_plan_scenarios.csv — те же исходные постановки во всех сценариях.",
              "- reranked_new_recommendations.csv — альтернативные списки новых постановок. Это аналитические сценарии, не замена plan.csv.",
              "- summary.json — точные результаты, допущения и контрольные суммы исходных файлов.",
             ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_table[["scenario", "original_retained_after_reranking", "original_pairs_over_25pct_risk"]].to_string(index=False))
    print(f"Во всех сценариях сохранены: {report['stable_in_all_scenarios']}/{len(original)}. Исходные файлы сдачи не изменены.")
    return 0
