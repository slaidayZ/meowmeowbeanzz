"""Write team/a/review/report.md and team/a/submission/method.md from the solution outputs.

  python team/a/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

A = Path(__file__).resolve().parent
R, S = A / "review", A / "submission"
LABEL = {"blend": "Смесь 1+2", "capacity_share": "Модель 1: ёмкость × доля (LAD)",
         "hurdle_gbm": "Модель 2: P(заказ) × объём (бустинг)", "blend_nocap": "Смесь без ёмкости/доли",
         "capacity_share_nocap": "Модель 1 без ёмкости/доли", "hurdle_gbm_nocap": "Модель 2 без ёмкости/доли",
         "blend_nomf": "Смесь без факторизации (прежняя версия)", "capacity_share_nomf": "Модель 1 без факторизации",
         "hurdle_gbm_nomf": "Модель 2 без факторизации", "starter_clean": "Стартер после очистки"}


def md(df: pd.DataFrame, digits: int = 3) -> str:
    df = df.copy()
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    body = ""
    for r in df.itertuples(index=False):
        body += "| " + " | ".join(f"{v:.{digits}f}".replace(".", ",") if isinstance(v, float) else str(v) for v in r) + " |\n"
    return head + body


def main() -> None:
    info = json.loads((R / "run_info.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(R / "model_comparison.csv")
    comp["модель"] = comp["модель"].map(LABEL)
    seg = pd.read_csv(R / "segments.csv")
    probq = pd.read_csv(R / "probability_quality.csv")
    over = pd.read_csv(R / "overfit_check.csv")
    params = pd.read_csv(R / "fold_params.csv")
    miss = pd.read_csv(R / "top_misses.csv", dtype=str).head(3)
    rule = pd.read_csv(R / "risk_rule.csv")
    sel = LABEL[info["selected"]]
    nomove = pd.read_csv(R / "no_movement_check.csv")
    plan = pd.read_csv(S / "plan.csv", dtype=str)
    pc = plan["action"].value_counts().to_dict()
    stall = int(plan["reason"].str.startswith("без движения").sum())
    plan_txt = (f"- current: {pc.get('current', 0)}; new: {pc.get('new', 0)} (до 15 на ТП, из всех пар без истории и не из val, по ожидаемой пользе S3);"
                f" do_not_sell: {pc.get('do_not_sell', 0)}, из них без движения (уже стоят) {stall},"
                f" пар без истории, которые не наберут min_pack, {pc.get('do_not_sell', 0) - stall}.\n"
                "- amount_kzt = units × цена, kg = units × вес (units округлены до 0,01 до умножения).")
    cols = ["модель", "MAE_log1p", "ошибка×", "WAPE,%", "в±30%,%", "прогноз/факт", "прошли бы в план", "доля провалов,%"]

    def segpick(model, cut):
        t = seg[(seg["модель"] == model) & (seg["срез"] == cut)][["значение", "n", "ошибка×", "прогноз/факт", "медиана_log(прогноз/факт)"]]
        return t

    fmt_sel, fmt_st, fmt_nc = (segpick(info["selected"], "формат (сеть отдельно)"), segpick("starter_clean", "формат (сеть отдельно)"),
                               segpick("blend_nocap", "формат (сеть отдельно)"))
    fmt = fmt_sel.merge(fmt_st, on=["значение", "n"], suffixes=("", " стартер")).merge(
        fmt_nc[["значение", "ошибка×", "прогноз/факт"]].rename(columns={"ошибка×": "ошибка× без ёмк.", "прогноз/факт": "прогноз/факт без ёмк."}), on="значение")
    other = pd.concat([segpick(info["selected"], c).assign(срез=c) for c in ["товарная группа", "новая точка", "местность", "крупные партии"]])
    big = seg[(seg["модель"] == info["selected"]) & (seg["n"] >= 90)]
    best_seg, worst_seg = big.sort_values("ошибка×").iloc[0], big.sort_values("ошибка×").iloc[-1]
    miss_txt = "\n".join(
        f"{i + 1}. {m.type}, «{m['name']}» ({m.group}): факт {float(m.units_per_month):.1f}, прогноз {float(m.pred):.1f} шт./мес.; "
        f"ёмкость группы {float(m.capacity):.0f} шт./мес., SKU группы в точке {int(float(m.n_sku))}, новая точка: {m.is_new_outlet}."
        for i, (_, m) in enumerate(miss.iterrows()))

    report = f"""# Команда А — отчёт

## Версии и запуск
- Python {info['python']}, numpy {info['numpy']}, pandas {info['pandas']}; {info['platform']}; только CPU, seed {info['seed']}.
- Команда: `python team/a/solution.py --data data` — {info['runtime_sec']} с на CPU (лимит 30 мин).
- Выбрана: **{sel}**; финальные параметры (подобраны CV по 5 частям): {info['final_params']}; факторизация: ранг {info['mf_rank']}, λ {info['mf_lambda']} (выбраны на 10% отложенных клеток истории).

## Метрики (вне обучения, 2 000 val-пар, 5 частей по магазинам)
{md(comp[cols])}
Тот же результат даёт общий `team/common/evaluate.py` на файлах `review/oof_pred_*.csv` (там колонка `pred`).
`review/oof.csv` — по требованию в формате `outlet_id,sku_id,fold,units_per_month` (прогноз, не округлён).

## Сегменты: формат (сети отдельно)
{md(fmt)}
## Остальные срезы ({sel})
{md(other[['срез', 'значение', 'n', 'ошибка×', 'прогноз/факт', 'медиана_log(прогноз/факт)']])}
Лучший крупный сегмент (n ≥ 90): {best_seg['срез']} = {best_seg['значение']}, ошибка× {best_seg['ошибка×']:.3f}.
Худший крупный сегмент: {worst_seg['срез']} = {worst_seg['значение']}, ошибка× {worst_seg['ошибка×']:.3f}.

## Вероятности и риск партии
{md(probq, 4)}
Отбор в план по обученному риску (пара предлагается, если 2×прогноз ≥ min_pack и риск < порога; OOF):
{md(rule)}
## План ТП и «сюда не продавать»
{plan_txt}

Проверка правила «без движения» на истории (правило на дату за 91 день до конца, смотрим следующие 61 день):
{md(nomove)}
## Переобучение
{md(over)}
Подбор параметров по частям:
{md(params)}
## Три крупнейших промаха
{miss_txt}

Покрытие 80%-диапазона на OOF: {info['oof_interval80_coverage']:.3f} (квантили взяты с тех же OOF-ошибок — ориентир, не независимая проверка).
"""
    (R / "report.md").write_text(report, encoding="utf-8")
    print("written", R / "report.md")


if __name__ == "__main__":
    main()
