"""Проверка чувствительных постановок и отдельный проект точечных изменений."""

import hashlib
import json

import numpy as np
import pandas as pd

from metrix.stress_test import KEYS, SCENARIOS, scenario_scales


def run_pair_review(config):
    paths = config["paths"]
    output = paths["reports_dir"] / "pair_review"
    output.mkdir(parents=True, exist_ok=True)
    source_plan = paths["submission_dir"] / "plan.csv"
    before = {name: hashlib.sha256((paths["submission_dir"] / name).read_bytes()).hexdigest()
              for name in ["plan.csv", "forecast.csv", "categories.csv", "method.md"]}
    original = pd.read_csv(source_plan)
    new_original = original[original.action.eq("new")]
    original_keys = set(map(tuple, new_original[KEYS].to_numpy()))
    sensitive = pd.read_csv(paths["reports_dir"] / "stress_test/review_first.csv")
    reviewed_keys = set(map(tuple, sensitive[KEYS].to_numpy()))
    rankings = pd.read_csv(paths["reports_dir"] / "stress_test/reranked_new_recommendations.csv")
    counts = rankings.groupby(KEYS).scenario.nunique().rename("selected_scenarios").reset_index()
    candidates = counts.merge(pd.read_csv(paths["reports_dir"] / "delivery/new_candidates.csv.gz"),
                              on=KEYS, validate="one_to_one")
    columns = KEYS + ["target_group_other_n_skus", "target_group_other_shipment_rows_all",
                      "target_group_other_gross_units_all", "target_group_other_trusted_units_all",
                      "target_group_other_days_since_last_order", "history_exposure_days"]
    features = pd.read_csv(paths["features_dir"] / "pair_features.csv.gz", usecols=columns)
    candidates = candidates.merge(features, on=KEYS, validate="one_to_one")
    candidates["trusted_unit_share"] = candidates.target_group_other_trusted_units_all / candidates.target_group_other_gross_units_all.where(candidates.target_group_other_gross_units_all > 0)
    candidates["review_issue"] = ""
    checks = [
        (candidates.target_group_other_n_skus < 2, "меньше двух других SKU группы"),
        (candidates.history_exposure_days < 60, "история короче 60 дней"),
        (candidates.trusted_unit_share.fillna(0) < .75, "более 25% штук группы в строках с диагностическим флагом"),
        (candidates.target_group_other_days_since_last_order.fillna(999) > 45, "нет отгрузок других SKU группы более 45 дней"),
    ]
    for mask, reason in checks:
        candidates.loc[mask, "review_issue"] = candidates.loc[mask, "review_issue"].map(lambda x: (x + "; " + reason).strip("; "))
    candidates["in_original_plan"] = [tuple(row) in original_keys for row in candidates[KEYS].to_numpy()]
    candidates["needs_review"] = [tuple(row) in reviewed_keys for row in candidates[KEYS].to_numpy()]

    oof = pd.read_csv(paths["reports_dir"] / "models/validation_predictions.csv")
    utility = np.zeros((len(candidates), len(SCENARIOS)))
    revenue = np.zeros_like(utility)
    risk = np.zeros_like(utility)
    for group, subset in candidates.groupby("group", sort=True):
        evidence = oof[oof.group.eq(group)]
        errors = np.log1p(evidence.actual.to_numpy()) - np.log1p(evidence.prediction.to_numpy())
        quantities = np.maximum(0, np.expm1(np.log1p(subset.units_per_month.to_numpy())[:, None] + errors[None, :]))
        for j, (_, _, global_, networks, pets) in enumerate(SCENARIOS):
            stressed = quantities * scenario_scales(subset, global_, networks, pets)[:, None]
            bad = 2 * stressed < subset.min_pack.to_numpy()[:, None]
            price = subset.price_kzt.to_numpy()[:, None]
            utility[subset.index, j] = np.where(bad, -subset.min_pack.to_numpy()[:, None] * price, stressed * price).mean(axis=1)
            revenue[subset.index, j] = stressed.mean(axis=1) * subset.price_kzt.to_numpy()
            risk[subset.index, j] = bad.mean(axis=1)

    # Analyst guardrails, not organizer rules; no search/tuning of these thresholds.
    thresholds = {"max_base_loss": .05, "min_worst_case_gain": .10,
                  "min_nonbase_scenarios_won": 6, "max_empirical_pack_risk": .25}
    options = []
    for i, old in candidates[candidates.needs_review].iterrows():
        alternatives = candidates[(~candidates.in_original_plan) & candidates.rep_id.eq(old.rep_id)
                                  & candidates.review_issue.eq("")]
        for j, alternate in alternatives.iterrows():
            base_loss = 1 - utility[j, 0] / utility[i, 0]
            worst_gain = utility[j].min() / utility[i].min() - 1
            won = int((utility[j, 1:] > utility[i, 1:] + 1e-6).sum())
            if (base_loss <= thresholds["max_base_loss"] and worst_gain >= thresholds["min_worst_case_gain"]
                    and won >= thresholds["min_nonbase_scenarios_won"] and risk[j].max() <= thresholds["max_empirical_pack_risk"]):
                options.append({"old_index": i, "new_index": j, "rep_id": old.rep_id,
                                "old_outlet_id": old.outlet_id, "old_sku_id": old.sku_id, "old_name": old["name"],
                                "new_outlet_id": alternate.outlet_id, "new_sku_id": alternate.sku_id, "new_name": alternate["name"],
                                "base_utility_loss_pct": base_loss * 100, "worst_utility_gain_pct": worst_gain * 100,
                                "nonbase_scenarios_won": won,
                                "old_selected_scenarios": old.selected_scenarios, "new_selected_scenarios": alternate.selected_scenarios,
                                "old_base_expected_revenue_kzt": revenue[i, 0], "new_base_expected_revenue_kzt": revenue[j, 0],
                                "old_worst_expected_utility_kzt": utility[i].min(), "new_worst_expected_utility_kzt": utility[j].min(),
                                "new_max_empirical_risk": risk[j].max(),
                                "new_group_other_skus": alternate.target_group_other_n_skus,
                                "new_group_shipment_rows": alternate.target_group_other_shipment_rows_all,
                                "new_history_days": alternate.history_exposure_days,
                                "new_group_trusted_unit_share": alternate.trusted_unit_share})
    used_old, used_new, swaps = set(), set(), []
    for row in sorted(options, key=lambda r: (-r["worst_utility_gain_pct"], r["base_utility_loss_pct"], r["rep_id"])):
        if row["old_index"] not in used_old and row["new_index"] not in used_new:
            swaps.append(row)
            used_old.add(row["old_index"])
            used_new.add(row["new_index"])
    swaps_df = pd.DataFrame(swaps) if swaps else pd.DataFrame(columns=[
        "rep_id", "old_outlet_id", "old_sku_id", "new_outlet_id", "new_sku_id",
        "base_utility_loss_pct", "worst_utility_gain_pct", "nonbase_scenarios_won"])
    swaps_df.to_csv(output / "proposed_swaps.csv", index=False, float_format="%.12g")
    reviewed = candidates.loc[candidates.needs_review].copy()
    reviewed["decision"] = np.where(reviewed.index.isin(used_old), "propose_swap",
                                     np.where(reviewed.review_issue.ne(""), "pilot_and_verify", "keep"))
    reviewed["max_empirical_risk"] = risk[reviewed.index].max(axis=1)
    reviewed.to_csv(output / "pair_decisions.csv", index=False, float_format="%.12g")
    pilots = reviewed[reviewed.decision.eq("pilot_and_verify")].copy()
    pilots["suggested_initial_order_units"] = pilots.min_pack
    pilots["monthly_forecast_unchanged"] = True
    pilots.to_csv(output / "pilot_checks.csv", index=False, float_format="%.12g")

    draft = original.copy()
    skus = pd.read_csv(paths["data_dir"] / "skus.csv").set_index("sku_id")
    for row in swaps:
        new = candidates.loc[row["new_index"]]
        mask = draft.outlet_id.eq(row["old_outlet_id"]) & draft.sku_id.eq(row["old_sku_id"])
        if mask.sum() != 1:
            raise ValueError("Неоднозначная исходная строка замены.")
        units = round(float(new.expected_units), 1)
        replacement = {"rep_id": new.rep_id, "outlet_id": new.outlet_id, "sku_id": new.sku_id,
                       "action": "new", "units": units, "amount_kzt": round(units * new.price_kzt),
                       "kg": round(units * float(skus.loc[new.sku_id, "weight_kg"]), 2),
                       "reason": "Консервативная альтернатива: лучше в 6+ стресс-сценариях; проверить условия постановки"}
        for key, value in replacement.items():
            draft.loc[mask, key] = value
    for row in pilots.itertuples():
        mask = draft.outlet_id.eq(row.outlet_id) & draft.sku_id.eq(row.sku_id)
        draft.loc[mask, "reason"] = f"Пилот одной минимальной партией {row.min_pack:g} шт.; проверить: {row.review_issue}"
    draft.sort_values(["rep_id", "action", "outlet_id", "sku_id"]).to_csv(output / "plan_conservative_draft.csv", index=False)
    if draft.duplicated(KEYS).any() or len(draft) != len(original):
        raise ValueError("После предложенных замен появились дубли или изменилось число строк.")
    if not draft[draft.action.eq("new")].groupby("rep_id").size().equals(new_original.groupby("rep_id").size()):
        raise ValueError("Изменилось число постановок у ТП.")
    outlets = pd.read_csv(paths["data_dir"] / "outlets.csv").set_index("outlet_id")
    if not draft.rep_id.equals(draft.outlet_id.map(outlets.rep_id)):
        raise ValueError("Рекомендация назначена чужому ТП.")
    new_keys = pd.MultiIndex.from_frame(draft.loc[draft.action.eq("new"), KEYS])
    for path in [paths["processed_dir"] / "history_pairs.csv", paths["data_dir"] / "val_pairs.csv"]:
        if new_keys.isin(pd.MultiIndex.from_frame(pd.read_csv(path)[KEYS])).any():
            raise ValueError("Предложена недопустимая новая постановка.")
    old_indices = candidates.index[candidates.in_original_plan].to_list()
    proposed_indices = [i for i in old_indices if i not in used_old] + sorted(used_new)
    impacts = []
    for j, (name, label, *_ ) in enumerate(SCENARIOS):
        old_u, new_u = utility[old_indices, j].sum(), utility[proposed_indices, j].sum()
        impacts.append({"scenario": name, "description": label,
                        "original_expected_utility_kzt": old_u, "proposed_expected_utility_kzt": new_u,
                        "utility_change_kzt": new_u - old_u,
                        "original_expected_revenue_kzt": revenue[old_indices, j].sum(),
                        "proposed_expected_revenue_kzt": revenue[proposed_indices, j].sum()})
    pd.DataFrame(impacts).to_csv(output / "plan_comparison.csv", index=False, float_format="%.12g")
    for name, digest in before.items():
        if hashlib.sha256((paths["submission_dir"] / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Исходная сдача изменена: {name}")
    decision_counts = reviewed.decision.value_counts().to_dict()
    summary = {"reviewed": len(reviewed), "decisions": decision_counts, "proposed_swaps": swaps,
               "analyst_thresholds": thresholds, "comparison": impacts,
               "submission_unchanged": True, "submission_sha256": before,
               "limitations": "Trade-offs use the same model and chosen stress scenarios; no independent evidence of better hidden S3. Pilot sizes are proposed first orders, not replacements for monthly units."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Проверка чувствительных постановок", "",
             f"Проверены {len(reviewed)} пары: предложено замен {len(swaps)}, пилотов с проверкой истории {len(pilots)}, без изменения выбора {decision_counts.get('keep', 0)}.",
             "Исходный plan.csv и остальные файлы сдачи не изменены. Альтернативный полный план сохранён отдельно как plan_conservative_draft.csv.", "",
             "## Предлагаемые замены", "",
             "| ТП | Было | Предлагается | Потеря базовой расчётной ценности строки | Улучшение худшего сценария |",
             "|---|---|---|---:|---:|"]
    for row in swaps:
        lines.append(f"| {row['rep_id']} | {row['old_outlet_id']}/{row['old_sku_id']}: {row['old_name']} | {row['new_outlet_id']}/{row['new_sku_id']}: {row['new_name']} | {row['base_utility_loss_pct']:.2f}% | +{row['worst_utility_gain_pct']:.1f}% |")
    lines += ["", "Замены выбраны только среди допустимых пар того же ТП, не входящих в исходный план. У альтернатив есть хотя бы два других SKU группы, не менее 60 дней истории, недавние отгрузки группы и не более 25% штук группы в помеченных строках.",
              "Дополнительные пороги аналитика: потеря базовой расчётной ценности строки не более 5%, улучшение худшего из девяти сценариев не менее 10%, преимущество в шести из восьми небазовых сценариев, риск партии не выше 25%. Это выбранные критерии осторожного варианта, не правила организаторов.", "",
              "## Что делать с остальными парами", "",
              "У пилотных пар недостаток или неоднозначность истории: меньше двух других товаров группы, история короче 60 дней, большая доля штук с диагностическим флагом или пауза группы более 45 дней. Флаги не доказывают ошибку данных или отсутствие спроса.",
              "Для них предлагается сначала проверить историю и согласовать пробную первую поставку в одну min_pack. Это отдельный размер первого заказа; месячный прогноз units не урезан до упаковки.", "",
              "| ТП | Пара | Что проверить | Первая пробная партия, шт. |", "|---|---|---|---:|"]
    for row in pilots.sort_values(["rep_id", "outlet_id", "sku_id"]).itertuples():
        lines.append(f"| {row.rep_id} | {row.outlet_id}/{row.sku_id} | {row.review_issue} | {row.min_pack:g} |")
    baseline_impact = impacts[0]
    severe = next(row for row in impacts if row["scenario"] == "networks_pets_30")
    lines += ["", f"## Эффект {len(swaps)} замен на весь план", "",
              f"Базовая расчётная выручка: {baseline_impact['original_expected_revenue_kzt']:,.0f} → {baseline_impact['proposed_expected_revenue_kzt']:,.0f} ₸/мес.",
              f"Расчётная ценность со штрафом в совместном сценарии сетей и кормов −30%: {severe['original_expected_utility_kzt']:,.0f} → {severe['proposed_expected_utility_kzt']:,.0f} ₸/мес.",
              "В пересечении «корм в сети» совместный сценарий уменьшает объём на 51% (0,7 × 0,7). Все девять сравнений — plan_comparison.csv.", "",
              "## Ограничения и файлы", "",
              "У всех рассматриваемых исходных пар риск партии в заданных стрессах не выше принятого порога. Изменение места в рейтинге не означает, что пару нельзя продавать. У сетей мало проверочных ответов; распределение рисков может переноситься неточно.",
              ("Предлагаемый вариант уменьшает чувствительность к выбранным шокам и немного жертвует базовой модельной оценкой. Улучшение фактической выручки или официального S3 не доказано; без проверки на скрытых данных нельзя объявить его победителем." if swaps else
               "Замен, удовлетворяющих всем критериям, не найдено. Состав постановок оставлен прежним; отдельный вариант только добавляет пометки о пилоте. Фактический эффект и официальный S3 не измерены."), "",
              "- pair_decisions.csv — решение и исторические признаки по каждой паре.",
              f"- proposed_swaps.csv — {len(swaps)} замен с показателями альтернатив.",
              "- pilot_checks.csv — пары для пробных поставок и проверки исходных документов.",
              "- plan_conservative_draft.csv — полный отдельный вариант плана; не применён к сдаче.",
              "- plan_comparison.csv и summary.json — расчёты и контрольные суммы исходной сдачи."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Проверено {len(reviewed)} пар: {decision_counts}. Исходный план не изменён.")
    print(f"Предложения: {output}")
    return 0
