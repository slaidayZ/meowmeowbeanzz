"""Build the local Team A interface (single HTML file, no network).

  python team/a/visualization/build_report.py

Reads team/a/review/*.csv and team/a/submission/*.csv produced by team/a/solution.py.
The page contains outlet and SKU identifiers: it is written to review/ (git-ignored), do not commit it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
ROOT = A.parents[1]
sys.path.insert(0, str(ROOT / "team" / "common"))
from evaluate import batch_risk, load, metrics  # noqa: E402  (shared evaluator functions)
STR = {"outlet_id": str, "sku_id": str, "rep_id": str}

MODEL_LABELS = {
    "blend": "Смесь 1+2",
    "capacity_share": "Модель 1: ёмкость × доля",
    "hurdle_gbm": "Модель 2: P(заказ) × объём",
    "blend_nocap": "Смесь без ёмкости/доли",
    "capacity_share_nocap": "Модель 1 без ёмкости/доли",
    "hurdle_gbm_nocap": "Модель 2 без ёмкости/доли",
    "blend_nomf": "Смесь без факторизации (прежняя версия)",
    "capacity_share_nomf": "Модель 1 без факторизации",
    "hurdle_gbm_nomf": "Модель 2 без факторизации",
    "starter_clean": "Стартер после очистки",
}


# Every model tried by Team A: OOF file in review/ -> (label, where it comes from, what it is).
# Missing files are skipped, so the page always shows what is actually on disk.
TRIED = [
    ("oof_pred_blend.csv", "Смесь 1+2 (текущая)", "solution.py", "LAD ёмкость×доля + hurdle-бустинг + факторизация; вес смеси подобран внутри 4 частей"),
    ("oof_pred_capacity_share.csv", "Модель 1: ёмкость × доля", "solution.py", "медианная регрессия в log1p на ёмкость группы, долю SKU, силу точки, факторизацию"),
    ("oof_pred_hurdle_gbm.csv", "Модель 2: P(заказ) × объём", "solution.py", "логистическая P(y>0) × L1-бустинг объёма; медиана смеси"),
    ("oof_pred_blend_nomf.csv", "Смесь без факторизации", "solution.py (абляция)", "та же смесь без признака факторизации = прежняя версия"),
    ("oof_pred_capacity_share_nomf.csv", "Модель 1 без факторизации", "solution.py (абляция)", ""),
    ("oof_pred_hurdle_gbm_nomf.csv", "Модель 2 без факторизации", "solution.py (абляция)", ""),
    ("oof_pred_blend_nocap.csv", "Смесь без ёмкости/доли", "solution.py (абляция)", "проверка гипотезы А: убраны признаки ёмкости и доли"),
    ("oof_pred_capacity_share_nocap.csv", "Модель 1 без ёмкости/доли", "solution.py (абляция)", ""),
    ("oof_pred_hurdle_gbm_nocap.csv", "Модель 2 без ёмкости/доли", "solution.py (абляция)", ""),
    ("oof_pred_blend_v1_before_mf.csv", "Смесь v1 (до факторизации, прошлый запуск)", "архив", "сохранённый OOF первой версии, 1,691×"),
    ("oof_pred_mf.csv", "Факторизация отдельно", "candidates.py", "точка×SKU ALS по истории + калибровка формат/группа на 4 частях"),
    ("oof_pred_blend_mf.csv", "Смесь v1 + факторизация (кандидат)", "candidates.py", "проверка перед включением в основную модель"),
    ("oof_pred_knn.csv", "KNN похожих точек отдельно", "candidates.py", "соседи того же формата, продающие SKU; профиль других товаров и размер"),
    ("oof_pred_blend_knn.csv", "Смесь v1 (без факторизации) + KNN (кандидат)", "candidates.py", ""),
    ("oof_pred_order_rhythm.csv", "Ритм заказов отдельно", "order_rhythm.py", "частота заказов × размер партии по SKU и формату"),
    ("oof_pred_blend_rhythm.csv", "Смесь v1 + признаки ритма (кандидат)", "order_rhythm_feature.py", ""),
    ("oof_pred_fm_hist.csv", "FM по истории отдельно", "candidates2.py", "факторизационная машина: факторы точки и SKU + признаки, без ответов val"),
    ("oof_pred_blend_fm_hist.csv", "Смесь + FM по истории (кандидат)", "candidates2.py", ""),
    ("oof_pred_fm_sel.csv", "FM с флагом «новая постановка» отдельно", "candidates2.py", "история + ответы 4 частей; флаг×формат/группа/SKU учит перекос выбора"),
    ("oof_pred_blend_fm_sel.csv", "Смесь + FM с флагом (кандидат)", "candidates2.py", "признак для обучающих строк — вложенный out-of-fold"),
    ("oof_pred_blend_hier.csv", "Смесь + иерархическая поправка (кандидат)", "candidates2.py", "остатки группа×формат → SKU×формат со сглаживанием"),
    ("oof_pred_lgbm.csv", "LightGBM отдельно", "candidates_gbm.py", "L1 в log1p, признаки смеси + категории SKU/район/ТП"),
    ("oof_pred_blend_lgbm.csv", "Смесь + LightGBM (кандидат)", "candidates_gbm.py", "вес подобран на внутренних OOF"),
    ("oof_pred_cat.csv", "CatBoost отдельно", "candidates_gbm.py", "MAE в log1p, категории нативно"),
    ("oof_pred_blend_cat.csv", "Смесь + CatBoost (кандидат)", "candidates_gbm.py", "вес подобран на внутренних OOF"),
    ("oof_pred_mf_knn.csv", "Факторизация + KNN отдельно (кандидат)", "candidates2.py --knn", "L1-калибровка по l_mf и l_knn"),
    ("oof_pred_blend12_knn.csv", "Смесь 1+2 + KNN (кандидат)", "candidates2.py --knn", "текущая смесь + признак похожих точек"),
    ("oof_pred_fm_hist_knn.csv", "FM по истории + KNN отдельно (кандидат)", "candidates2.py --knn", "L1-калибровка по l_fm_hist и l_knn"),
    ("oof_pred_blend_fm_hist_knn.csv", "Смесь + FM по истории + KNN (кандидат)", "candidates2.py --knn", "текущая смесь + l_fm_hist + l_knn"),
    ("oof_pred_fm_sel_knn.csv", "FM с флагом + KNN отдельно (кандидат)", "candidates2.py --knn", "L1-калибровка по вложенному OOF l_fm_sel и l_knn"),
    ("oof_pred_blend_fm_sel_knn.csv", "Смесь + FM с флагом + KNN (кандидат)", "candidates2.py --knn", "текущая смесь + l_fm_sel + l_knn"),
    ("oof_pred_capacity_share_knn.csv", "Ёмкость × доля + KNN (кандидат)", "candidates_knn.py", "часть 1 смеси с признаком l_knn"),
    ("oof_pred_hurdle_gbm_knn.csv", "Бустинг (hurdle) + KNN (кандидат)", "candidates_knn.py", "часть 2 смеси с признаком l_knn"),
    ("oof_pred_blend_nocap_knn.csv", "Смесь без ёмкости + KNN (кандидат)", "candidates_knn.py", "признаки ABLATION + l_knn"),
    ("oof_pred_blend_hier_knn.csv", "Смесь + KNN + иерархическая поправка (кандидат)", "candidates2.py --knn", "поправка остатков группа×формат, SKU×формат"),
    ("oof_pred_starter_clean.csv", "Стартер после очистки", "solution.py", "логика starter_oof на очищенных штуках"),
    ("starter_raw_common.csv", "Стартер на сырых данных", "team/common/starter_oof.py", "эталон 2,609×"),
]


# --finalists: the same page with only these models (team choice between the four finalists, starter as baseline)
FINALISTS = {"oof_pred_blend.csv", "oof_pred_capacity_share.csv", "oof_pred_blend_fm_hist.csv",
             "oof_pred_blend_hier.csv", "oof_pred_starter_clean.csv"}
ONLY: set | None = None


def tried_models(data: Path, review: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    outlets = pd.read_csv(data / "outlets.csv", dtype=STR)
    new = dict(zip(outlets["outlet_id"], np.where(outlets["opened_at"].notna(), "новая точка", "работает >3 мес.")))
    rows, segs = [], []
    for fname, label, src, desc in TRIED:
        if ONLY is not None and fname not in ONLY:
            continue
        path = review / fname
        if not path.exists():
            continue
        df = load(data, path)
        df["новая точка"] = df["outlet_id"].astype(str).map(new)
        lae = np.abs(np.log1p(df["pred"]) - np.log1p(df["units_per_month"]))
        fold_err = df.assign(e=lae).groupby("fold")["e"].mean()
        grp_err = df.assign(e=lae).groupby("group")["e"].mean()
        hardest = f"{grp_err.idxmax()} ({np.exp(grp_err.max()):.3f}×)".replace(".", ",")
        rows.append({"модель": label, "источник": src, **metrics(df["pred"], df["units_per_month"]),
                     "MAE_log1p": float(lae.mean()), **batch_risk(df), "самая сложная группа": hardest,
                     "по частям (MAE log1p)": " / ".join(f"{x:.3f}" for x in fold_err), "что это": desc, "файл": fname})
        for col, title in (("type", "тип точки"), ("сегмент_KA", "сети / не сети"), ("group", "товарная группа"),
                           ("новая точка", "новая точка"), ("fold", "часть (фолд)")):
            for key, g in df.groupby(col):
                m = metrics(g["pred"], g["units_per_month"])
                segs.append({"модель": label, "срез": title, "значение": str(key), "n": m["n"],
                             "MAE_log1p": float(np.log(m["ошибка×"])), "ошибка×": m["ошибка×"],
                             "WAPE,%": m["WAPE,%"], "в±30%,%": m["в±30%,%"], "прогноз/факт": m["прогноз/факт"]})
    comp = pd.DataFrame(rows).sort_values("ошибка×").reset_index(drop=True)
    cols = ["модель", "ошибка×", "MAE_log1p", "WAPE,%", "в±30%,%", "прогноз/факт", "самая сложная группа", "прошли бы в план",
            "из них провал партии", "доля провалов,%", "по частям (MAE log1p)", "источник", "что это", "файл"]
    return comp[cols], pd.DataFrame(segs)


def packed(df: pd.DataFrame, digits: int = 2) -> dict:
    """Like records(), but text columns are dictionary-encoded (unpacked by the page on load): big plan tables."""
    T = records(df, digits)
    dicts = {}
    for i, c in enumerate(T["cols"]):
        if not pd.api.types.is_numeric_dtype(df[c]):
            codes, uniq = pd.factorize(df[c].astype(object).where(df[c].notna(), None), use_na_sentinel=True)
            dicts[i] = [None if u is None else str(u) for u in uniq]
            for r, k in zip(T["rows"], codes.tolist()):
                r[i] = k
    T["dicts"] = dicts
    return T


def records(df: pd.DataFrame, digits: int = 3) -> dict:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(digits)
    df = df.astype(object).where(df.notna(), None)
    return {"cols": list(df.columns), "rows": df.to_numpy().tolist()}



SHORTLIST = [
    ("blend", "Смесь 1+2 (текущая)", "средняя", "рекомендация Claude",
     ["лучшая или почти лучшая ошибка× (1,644) и самая ровная по частям (худшая часть 1,662)",
      "весь подбор параметров вложен в 4 обучающие части — утечки нет",
      "бустинг (вес 0,1) страхует нелинейные случаи формулы ёмкость × доля",
      "только numpy/pandas, ~7 мин, воспроизводимо побайтно; план, риск и отчёт уже на ней"],
     ["две модели, а бустинг почти ничего не добавляет",
      "систематически занижает (прогноз/факт 0,78), сильнее всего в кормах для животных (~в 2 раза)"]),
    ("capacity_share", "Ёмкость × доля отдельно", "низкая", "альтернатива",
     ["та же точность (1,6446), лучше смеси в 3 из 5 частей, та же оценка S3",
      "одна линейная L1-модель: каждое число объяснимо жюри",
      "меньше риск переобучения, проще запуск"],
     ["нет страховки бустингом, худшая часть чуть хуже (1,666)",
      "переход требует перестроить план и отчёт перед сдачей"]),
    ("blend_fm_hist", "Смесь + FM по истории", "высокая", "не сейчас",
     ["меньше всего провалов партии (19,4%)", "самая высокая оценка S3 (+2%)"],
     ["лучше смеси только в 2 из 5 частей, худшая часть хуже (1,671) — выигрыш может быть шумом",
      "+150 строк ручной FM, параметры зафиксированы без подбора — хрупко"]),
    ("blend_hier", "Смесь + иерархическая поправка", "средняя", "нет",
     ["без ухудшения ошибки, чуть лучше в сетях"], ["выигрыша нет: лучше в 2 из 5 частей, провалов больше"]),
    ("blend_fm_sel_knn", "Смесь + FM с флагом + KNN", "очень высокая", "нет",
     ["лучше смеси в 3 из 5 частей, оценка S3 +0,8%"],
     ["три надстройки ради разницы в пределах шума", "вложенный OOF для FM — долго и трудно объяснить"]),
    ("blend_lgbm", "Смесь + LightGBM", "высокая", "нет",
     ["на уровне смеси, провалов чуть меньше"],
     ["лучше в 2 из 5 частей", "внешняя библиотека: нужно фиксировать seed, deterministic, num_threads"]),
    ("blend_nomf", "Смесь v1 (без факторизации)", "средняя", "ориентир",
     ["проще: без факторизации"], ["хуже во всех 5 частях (1,691), провалов 22,8%"]),
]


def shortlist(data: Path, review: Path) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    v = pd.read_csv(data / "val_pairs.csv", dtype=STR).merge(
        pd.read_csv(review / "oof.csv", dtype=STR)[["outlet_id", "sku_id", "fold"]]).merge(
        pd.read_csv(data / "skus.csv", dtype=STR)[["sku_id", "min_pack", "price_kzt", "group"]])
    for c in ("units_per_month", "min_pack", "price_kzt"):
        v[c] = pd.to_numeric(v[c])
    y = v["units_per_month"].to_numpy(float)
    ok = 2 * y >= v["min_pack"].to_numpy()
    s3 = np.where(ok, y * v["price_kzt"], -v["min_pack"] * v["price_kzt"])
    preds = {}
    for f, *_ in SHORTLIST:
        path = review / f"oof_pred_{f}.csv"
        if path.exists():
            preds[f] = v[["outlet_id", "sku_id"]].merge(pd.read_csv(path, dtype=STR), how="left")["pred"].astype(float).to_numpy()
    eb = pd.Series(np.abs(np.log1p(preds["blend"]) - np.log1p(y))).groupby(v["fold"]).mean()
    rows, folds, cards = [], [], []
    for f, label, cx, verdict, pros, cons in SHORTLIST:
        if ONLY is not None and f"oof_pred_{f}.csv" not in ONLY:
            continue
        if f not in preds:
            continue
        pr = preds[f]
        e = pd.Series(np.abs(np.log1p(pr) - np.log1p(y)))
        ef = e.groupby(v["fold"]).mean()
        eg = e.groupby(v["group"]).mean()
        pick = 2 * pr >= v["min_pack"].to_numpy()
        rows.append({"модель": label, "вывод": verdict, "сложность": cx, "ошибка×": float(np.exp(e.mean())),
                     "лучше Смеси 1+2, частей из 5": "—" if f == "blend" else int((ef < eb).sum()),
                     "худшая часть ×": float(np.exp(ef.max())), "разброс частей ×": float(np.exp(ef.max() - ef.min())),
                     "прогноз/факт": float(pr.sum() / y.sum()), "WAPE,%": float(100 * np.abs(pr - y).sum() / y.sum()),
                     "взяли бы (2×прогноз ≥ min_pack)": int(pick.sum()), "провалы партии,%": float(100 * (~ok[pick]).mean()),
                     "оценка S3, млн ₸": float(s3[pick].sum() / 1e6),
                     "худшая группа": f"{eg.idxmax()} ({np.exp(eg.max()):.3f}×)".replace(".", ",")})
        folds.append({"модель": label, **{f"часть {k}": float(np.exp(ef[k])) for k in sorted(ef.index)}})
        cards.append({"label": label, "verdict": verdict, "pros": pros, "cons": cons})
    return pd.DataFrame(rows), pd.DataFrame(folds), cards


def plan_views(sub: Path, skus: pd.DataFrame, outlets: pd.DataFrame):
    risk = pd.read_csv(sub / "pair_risk.csv", dtype=STR)
    for c in risk.columns:
        if c not in ("outlet_id", "sku_id", "rep_id", "type", "format", "group", "action", "reason"):
            risk[c] = pd.to_numeric(risk[c])
    risk = risk.merge(skus[["sku_id", "name"]], on="sku_id")
    risk["уверенность"] = np.where(risk["risk_min_pack"] < 0.3, "высокая", np.where(risk["risk_min_pack"] < 0.5, "средняя", "низкая"))
    # ~70k candidate pairs: keep plan rows (new, do_not_sell) and the 4,000 test pairs; reserve of the other pairs
    # is in the "all 120,000 pairs" tab / pairs_120k.html
    risk["test"] = np.where(risk["is_test"].astype(str) == "True", "да", "")
    keep = risk["action"].isin(["new", "do_not_sell"]) | (risk["test"] == "да")
    risk_view = risk[keep][["rep_id", "outlet_id", "type", "sku_id", "name", "group", "test", "action", "pred", "low_80",
                            "high_80", "min_pack", "risk_min_pack", "уверенность", "expected_value_kzt", "amount_kzt", "reason"]]

    plan = pd.read_csv(sub / "plan.csv", dtype=STR)
    for c in ("units", "amount_kzt", "kg"):
        plan[c] = pd.to_numeric(plan[c])
    plan = plan.merge(skus[["sku_id", "name"]], on="sku_id").merge(outlets[["outlet_id", "type"]], on="outlet_id")
    stocked = (plan["action"] == "current") | plan["reason"].str.startswith(("без движения", "перестали заказывать"))
    cur = plan[stocked][["rep_id", "outlet_id", "type", "sku_id", "name", "action", "units", "amount_kzt", "kg", "reason"]]
    return risk, risk_view, plan, cur


FIN_LABELS = {"blend": "Смесь 1+2", "capacity_share": "Ёмкость × доля", "blend_fm_hist": "Смесь + FM по истории",
              "blend_hier": "Смесь + иерархия"}


def plan_variants(review: Path, skus: pd.DataFrame, outlets: pd.DataFrame):
    """Plan/forecast/risk of each finalist (finalists.py) for the model switcher + a comparison of their plans."""
    base_new = None
    variants, rows = {}, []
    for name, label in FIN_LABELS.items():
        d = review / "finalists" / name
        if not (d / "pair_risk.csv").exists():
            continue
        risk, risk_view, plan, cur = plan_views(d, skus, outlets)
        new = risk[risk["action"] == "new"]
        keys = set(new["outlet_id"] + "|" + new["sku_id"])
        base_new = keys if base_new is None else base_new
        variants[label] = {"risk": packed(risk_view, 2)}  # stocked pairs (current) do not depend on the model
        rows.append({"модель": label, "new": len(new), "выручка new, ₸/мес": float(new["amount_kzt"].sum()),
                     "ожидаемая польза S3, ₸/мес": float(new["expected_value_kzt"].sum()),
                     "средний риск партии new": float(new["risk_min_pack"].mean()),
                     "do_not_sell (новые пары)": int((risk["action"] == "do_not_sell").sum()),
                     "new из test-пар": int(new["is_test"].astype(str).eq("True").sum()),
                     "do_not_sell всего": int((plan["action"] == "do_not_sell").sum()),
                     "совпадает new со Смесью 1+2": f"{len(keys & base_new)} из {len(keys)}",
                     "средний прогноз пар без истории": float(risk["pred"].mean())})
    return variants, pd.DataFrame(rows)


def all_pairs_compare(review: Path, skus: pd.DataFrame, outlets: pd.DataFrame):
    """Finalists on all 120,000 pairs (no answers there: compare the forecasts, not the error)."""
    preds = {}
    for name, label in FIN_LABELS.items():
        f = review / "finalists" / name / "all_pairs_pred.csv"
        if f.exists():
            preds[label] = pd.read_csv(f, dtype=STR)
    if not preds:
        return None, None
    base_label = next(iter(preds))
    base = preds[base_label]
    ka = set(outlets.loc[outlets["is_key_account"].astype(str) == "1", "outlet_id"])
    sk = skus.set_index("sku_id")
    rows, grp = [], []
    for label, d in preds.items():
        d = d.copy()
        d["pred"] = d["pred"].astype(float)
        d["group"] = d["sku_id"].map(sk["group"])
        pack = d["sku_id"].map(sk["min_pack"]).astype(float)
        price = d["sku_id"].map(sk["price_kzt"]).astype(float)
        lp, lb = np.log1p(d["pred"]), np.log1p(base["pred"].astype(float))
        rows.append({"модель": label, "пар": len(d), "средний прогноз, шт./мес": float(d["pred"].mean()),
                     "медиана прогноза": float(d["pred"].median()),
                     "сумма прогноза, тыс. шт./мес": float(d["pred"].sum() / 1e3),
                     "потенциал, млн ₸/мес": float((d["pred"] * price).sum() / 1e6),
                     "наберут min_pack за 2 мес., %": float(100 * (2 * d["pred"] >= pack).mean()),
                     "средний прогноз сетей": float(d.loc[d["outlet_id"].isin(ka), "pred"].mean()),
                     "отличие от Смеси 1+2 (exp mean |Δlog1p|)": float(np.exp(np.mean(np.abs(lp - lb)))),
                     "корреляция log с Смесью 1+2": float(np.corrcoef(lp, lb)[0, 1]),
                     "категория совпадает со Смесью 1+2, %": float(100 * (d["category"] == base["category"]).mean())})
        for g, h in d.groupby("group"):
            grp.append({"модель": label, "группа": g, "средний прогноз": float(h["pred"].mean()),
                        "медиана": float(h["pred"].median()),
                        "наберут min_pack, %": float(100 * (2 * h["pred"] >= pack[h.index]).mean())})
    return pd.DataFrame(rows), pd.DataFrame(grp)


def backtest_tables(review: Path):
    """MAE of the finalists on historical placements (finalists.py backtest): all, sold (fact > 0), zero fact."""
    f = review / "finalists" / "backtest.csv"
    if not f.exists():
        return None, None
    b = pd.read_csv(f)
    y = b["units_per_month"].to_numpy(float)
    labs = {**FIN_LABELS, "starter_clean": "Стартер после очистки"}
    e = lambda p_, y_: float(np.exp(np.mean(np.abs(np.log1p(p_) - np.log1p(y_)))))  # noqa: E731
    pos = y > 0
    months = sorted(b["placed"].unique())
    VAL_ZERO = 0.027  # share of zero answers among val pairs
    base = {}
    rows, grp = [], []
    for m, lab in labs.items():
        pr = b[m].to_numpy(float)
        pm = {mo: e(pr[b["placed"] == mo], y[b["placed"] == mo]) for mo in months}
        if m == "blend":
            base = pm
        rows.append({"модель": lab, "пар": len(b), "ошибка× все": e(pr, y), "MAE_log1p все": float(np.mean(np.abs(np.log1p(pr) - np.log1p(y)))),
                     f"ошибка× факт>0 (n={int(pos.sum())})": e(pr[pos], y[pos]),
                     f"ошибка× факт=0 (n={int((~pos).sum())})": e(pr[~pos], y[~pos]),
                     "MAE_log1p без нулей": float(np.mean(np.abs(np.log1p(pr[pos]) - np.log1p(y[pos])))),
                     "MAE_log1p при нулях как в val (2,7%)": float(VAL_ZERO * np.mean(np.abs(np.log1p(pr[~pos]) - np.log1p(y[~pos])))
                                                                 + (1 - VAL_ZERO) * np.mean(np.abs(np.log1p(pr[pos]) - np.log1p(y[pos])))),
                     "прогноз/факт без нулей": float(pr[pos].sum() / y[pos].sum()),
                     "WAPE,%": float(100 * np.abs(pr - y).sum() / y.sum()), "прогноз/факт": float(pr.sum() / y.sum()),
                     **{f"ошибка× {mo}": v for mo, v in pm.items()}})
        for g, h in b.groupby("group"):
            hp = h["units_per_month"] > 0
            mae_p = float(np.mean(np.abs(np.log1p(h[m][hp]) - np.log1p(h["units_per_month"][hp]))))
            grp.append({"модель": lab, "группа": g, "пар": len(h), "ошибка× все": e(h[m], h["units_per_month"]),
                        "ошибка× факт>0": e(h[m][hp], h["units_per_month"][hp]), "MAE_log1p без нулей": mae_p,
                        "прогноз/факт": float(h[m].sum() / h["units_per_month"].sum())})
    t = pd.DataFrame(rows)
    t.insert(2, "лучше Смеси 1+2, месяцев", ["—" if r["модель"] == "Смесь 1+2" else
                                             int(sum(r[f"ошибка× {mo}"] < base[mo] for mo in months)) for r in rows])
    return t, pd.DataFrame(grp)


def build(data: Path, review: Path, sub: Path, out: Path) -> None:
    skus = pd.read_csv(data / "skus.csv", dtype=STR)
    outlets = pd.read_csv(data / "outlets.csv", dtype=STR)
    reps = pd.read_csv(data / "reps.csv", dtype=STR)
    comp, seg = tried_models(data, review)
    short, short_folds, short_cards = shortlist(data, review)
    cal = pd.read_csv(review / "calibration.csv")
    probq = pd.read_csv(review / "probability_quality.csv")
    misses = pd.read_csv(review / "top_misses.csv", dtype=STR)
    info = json.loads((review / "run_info.json").read_text(encoding="utf-8"))
    audit = pd.read_csv(review / "data_audit.csv")

    risk, risk_view, plan, cur = plan_views(sub, skus, outlets)

    cap = pd.read_csv(sub / "capacity.csv", dtype=STR)
    for c in ("raw_cap", "capacity", "fmt_group_med", "n_sku", "strength_group"):
        cap[c] = pd.to_numeric(cap[c])
    cap = cap.merge(outlets[["outlet_id", "rep_id"]], on="outlet_id")
    cap_view = cap[["rep_id", "outlet_id", "format", "group", "n_sku", "raw_cap", "fmt_group_med", "strength_group", "capacity"]]

    rep_list = [{"id": r.rep_id, "name": r.rep_name, "sv": r.supervisor_id} for r in reps.itertuples()]
    payload = {
        "info": info,
        "audit": records(audit),
        "models": records(comp),
        "short": records(short), "shortFolds": records(short_folds), "shortCards": short_cards,
        "finSeg": records(pd.read_csv(review / "finalists_segments.csv")) if (review / "finalists_segments.csv").exists() else None,
        "catCheck": records(pd.read_csv(review / "category_check.csv")) if (review / "category_check.csv").exists() else None,
        "segments": records(seg),
        "calibration": records(cal),
        "probq": records(probq, 4),
        "misses": records(misses),
        "risk": packed(risk_view, 2),
        "current": packed(cur, 2),
        "capacity": records(cap_view, 2),
        "reps": rep_list,
        "nomove": records(pd.read_csv(review / "no_movement_check.csv")),
    }
    if ONLY is not None:
        bt, bt_grp = backtest_tables(review)
        if bt is not None:
            payload["bt"] = records(bt)
            payload["btGrp"] = records(bt_grp)
        all_cmp, all_grp = all_pairs_compare(review, skus, outlets)
        if all_cmp is not None:
            payload["allCmp"] = records(all_cmp)
            payload["allGrp"] = records(all_grp)
        variants, compare = plan_variants(review, skus, outlets)
        if variants:
            payload["variants"] = variants
            payload["planCompare"] = records(compare)
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    pairs_block = ""
    if payload.get("variants"):
        from build_pairs import pairs_html
        doc = pairs_html(data, review, sub).replace("</script", "<\\/script")
        pairs_block = ('<section id="pairs"><div class="card"><p class="muted">Все 120 000 пар «точка × товар»: категория, '
                       'прогноз, статус пары и действие в плане выбранной модели. Пары val и с историей оставлены, у каждой — статус.</p>'
                       '<iframe id="pairsFrame" style="width:100%;height:82vh;border:0"></iframe></div></section>'
                       f'<script type="text/plain" id="pairsDoc">{doc}</script>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", blob).replace("<!--PAIRS-->", pairs_block), encoding="utf-8")
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB)")


HTML = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Команда А · ёмкость, доля, риск партии</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e3e2dc;--acc:#2f6f8f;--good:#2e7d4f;--bad:#b3412e;--mid:#b07d16}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink)}
header{position:relative;padding:18px 24px;border-bottom:1px solid var(--line);background:var(--card)}h1{margin:0;font-size:20px}
header p{margin:4px 0 0;color:var(--mute)}nav{display:flex;gap:4px;padding:8px 24px;background:var(--card);border-bottom:1px solid var(--line);flex-wrap:wrap;position:sticky;top:0;z-index:2}
nav button{border:1px solid var(--line);background:#fff;padding:6px 12px;border-radius:6px;cursor:pointer;font:inherit}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}main{padding:16px 24px;max-width:1500px}
section{display:none}section.on{display:block}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:14px}
h2{font-size:16px;margin:0 0 8px}h3{font-size:14px;margin:12px 0 6px}.kpis{display:flex;gap:12px;flex-wrap:wrap}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:160px}.kpi b{display:block;font-size:22px}.kpi span{color:var(--mute);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{position:sticky;top:0;background:#f0efea;cursor:pointer;user-select:none}td.n{text-align:right;font-variant-numeric:tabular-nums}
.wrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:6px}.tools{display:flex;gap:8px;align-items:center;margin:6px 0;flex-wrap:wrap}
input,select{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px}.muted{color:var(--mute)}.pill{padding:1px 7px;border-radius:10px;font-size:12px;color:#fff}
.new{background:var(--good)}.reserve{background:#999}.do_not_sell{background:var(--bad)}.current{background:var(--acc)}
.bar{display:flex;align-items:center;gap:8px;margin:3px 0}.bar .lab{width:380px;font-size:13px}.bar .track{flex:1;background:#eee;height:16px;border-radius:3px;position:relative}
.bar .fill{height:100%;border-radius:3px;background:var(--acc)}.bar .val{width:90px;text-align:right;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:1000px){.grid2{grid-template-columns:1fr}}
</style></head><body>
<header><div id="modelPick" style="position:absolute;top:14px;right:24px;text-align:right"></div><h1>Команда А · ёмкость точки × доля товара, риск минимальной партии</h1>
<p>Прогноз средней месячной отгрузки (январь–февраль 2027) после постановки в декабре 2026. Это <b>отгрузки дистрибьютора</b>, а не продажи с полки. Ошибки — вне обучения (5 частей по магазинам).</p></header>
<nav id="nav"></nav><main><!--PAIRS-->
<section id="rep"><div class="card"><div class="tools"><label>Торговый представитель <select id="repSel"></select></label><span id="repKpi" class="muted"></span></div>
<div class="kpis" id="repKpis"></div></div>
<div class="card"><h2>Новые пары ТП (без истории, не из val): new (до 15), do_not_sell (не наберёт партию) и резерв вне плана</h2><div id="repRisk"></div></div>
<div class="card"><h2>Текущие позиции ТП (current) и товары без движения (do_not_sell)</h2><div id="repCur"></div></div></section>
<section id="models"><div class="kpis" id="kpis"></div><div class="card"><h2>Все проверенные модели (OOF, 2 000 val-пар)</h2><p class="muted">Каждая модель, которую пробовала команда А: основной запуск, абляции и эксперименты. Метрики посчитаны функциями общего team/common/evaluate.py по её OOF-файлу. Ошибка× = exp(среднее |log1p(прогноз) − log1p(факт)|), меньше — лучше. «Без ёмкости/доли» — абляция гипотезы А. Провалы партии — пары, где 2×прогноз ≥ min_pack, а факт за 2 мес. меньше min_pack.</p><div id="modelBars"></div><div id="modelTab"></div></div><div class="card" id="mdBtCard" style="display:none"><h2>Бэктест на исторических постановках (настоящие отгрузки)</h2><p class="muted">Постановка — пара, у которой первый документ пришёлся на июнь, июль, август или сентябрь 2026 (до этого 6+ месяцев без неё). Признаки пересчитаны по истории до конца предыдущего месяца, модели обучены на val; ответ — средние отгрузки за 2 следующих месяца, нули включены (как в кейсе: постановка в декабре, ответ — январь–февраль). Осторожно: эти постановки выбирали сами ТП, и 47% из них — разовый завоз без повторного заказа (в val таких 2,7%), поэтому «ошибка× все» намного выше, чем на val. Сравнимо с val — «MAE без нулей» и «MAE при нулях как в val»: во втором доля нулей взвешена до 2,7%, как в val '
 '(MAE Смеси 1+2 на val — 0,50). Нули убраны по ответу, который заранее неизвестен, поэтому это оценка на прижившихся постановках, а не реальная точность.</p><div id="mdBtTab"></div><h2 style="margin-top:14px">По товарным группам</h2><div id="mdBtGrp"></div></div><div class="card" id="mdAllCard" style="display:none"><h2>Все 120 000 пар: как модели прогнозируют</h2><p class="muted">Ответов для 120 000 пар нет — ошибку здесь посчитать нельзя (она только на 2 000 val-парах). Сравниваем сами прогнозы: уровень, долю пар, где за 2 месяца наберётся min_pack, и насколько модель расходится со Смесью 1+2 по прогнозу и по категории.</p><div id="mdAllTab"></div><h2 style="margin-top:14px">По товарным группам</h2><div id="mdAllGrp"></div></div></section>
<section id="choice"><div class="card"><h2>Общая основа всех финалистов: ёмкость × доля</h2>
<p class="muted">Все четыре финалиста — не разные подходы, а один подход в четырёх вариантах. Сначала по истории отгрузок (без ответов val) для каждой пары «точка × товар» считается, сколько точка может продать, а модели потом только уточняют эту оценку.</p>
<ol style="line-height:1.55">
<li><b>Ёмкость группы</b> — сколько точка в месяц продаёт всей товарной группы (шоколад, корма, напитки, снеки, импульс): отгрузки группы ÷ активные месяцы (с первой отгрузки, не больше 12). Сглаживается к <i>норме формата</i> = медиана формата × <i>сила точки</i> (насколько она продаёт больше/меньше своего формата по тем же товарам; при малом числе наблюдений стянута к 0) × поправка на площадь и кассы. Мало товаров группы — больше вес нормы, поэтому ёмкость есть и у точки, которая группу не брала.</li>
<li><b>Доля товара</b> — какую часть группы он забирает у точек, где стоит и заказывался 2+ раза, нормированная на число товаров группы (1,0 = средний товар). Медиана по формату, стянутая к медиане по всем форматам.</li>
<li><b>Базовый прогноз</b> = ёмкость на товарный слот × доля. Пример: 100 шоколадок/мес на 10 видов → 10 шт. на слот; батончик в 1,3 раза лучше среднего → <b>13 шт.</b> Второй вариант: типичные продажи товара в формате × сила точки в группе × размер.</li>
<li><b>Модели</b> учатся на val: 14 признаков ёмкости/доли + 9 общих (цена, упаковка, площадь, кассы, распространённость товара, новая точка…) + факторизация. В основном они переводят исторический уровень в уровень новой постановки (медиана ≈ 0,44 от истории — перекос выбора).</li>
</ol>
<table><thead><tr><th>модель</th><th>основа</th><th>что поверх</th></tr></thead><tbody>
<tr><td>Ёмкость × доля</td><td>24 признака</td><td>медианная регрессия на логарифмах — прямая реализация идеи</td></tr>
<tr><td>Смесь 1+2</td><td>те же 24</td><td>0,9 × «ёмкость × доля» + 0,1 × двухступенчатая модель («будет ли заказ» × «сколько») на тех же признаках</td></tr>
<tr><td>Смесь + FM по истории</td><td>те же 24 + 1</td><td>добавлен прогноз FM: свойства точки (формат, район, ТП, площадь) × свойства товара (группа, цена, упаковка) по всей истории</td></tr>
<tr><td>Смесь + иерархия</td><td>прогноз Смеси</td><td>минус её средняя ошибка по «группа × формат», затем «товар × формат», со сглаживанием</td></tr>
</tbody></table>
<p style="margin-top:10px"><b>Основа решает всё:</b> та же Смесь без признаков ёмкости и доли — 1,683× вместо 1,644× на val (−2,3%), стартер — 2,555×; надстройки над основой меняют ошибку не больше чем на 0,1% на val и ~1% на бэктесте. Выбор финалиста — тонкая настройка; объяснять на защите стоит ёмкость и долю.</p></div><div class="card"><h2>Выбор модели: финальные кандидаты (решение команды ещё не принято)</h2><p class="muted">OOF на 2 000 val-пар, 5 общих частей по точкам. Оценка S3 — грубая проверка бизнес-правила на val: пара берётся, если 2×прогноз ≥ min_pack; если факт за 2 мес. ≥ min_pack — +выручка за месяц, иначе −стоимость min_pack. Разница между верхними моделями &lt; 0,2% по ошибке — в пределах шума, поэтому решают устойчивость по частям и простота.</p><div id="choiceBars"></div><div id="choiceTab"></div></div><div class="card"><h2>Ошибка× по частям</h2><p class="muted">Меньше — лучше. Модель, которая выигрывает только в части частей, не даёт устойчивого улучшения.</p><div id="choiceFolds"></div></div><div class="card" id="chBtCard" style="display:none"><h2>Бэктест на исторических постановках (настоящие отгрузки)</h2><p class="muted">Постановка — пара, у которой первый документ пришёлся на июнь, июль, август или сентябрь 2026 (до этого 6+ месяцев без неё). Признаки пересчитаны по истории до конца предыдущего месяца, модели обучены на val; ответ — средние отгрузки за 2 следующих месяца, нули включены (как в кейсе: постановка в декабре, ответ — январь–февраль). Осторожно: эти постановки выбирали сами ТП, и 47% из них — разовый завоз без повторного заказа (в val таких 2,7%), поэтому «ошибка× все» намного выше, чем на val. Сравнимо с val — «MAE без нулей» и «MAE при нулях как в val»: во втором доля нулей взвешена до 2,7%, как в val '
 '(MAE Смеси 1+2 на val — 0,50). Нули убраны по ответу, который заранее неизвестен, поэтому это оценка на прижившихся постановках, а не реальная точность.</p><div id="chBtTab"></div><h2 style="margin-top:14px">По товарным группам</h2><div id="chBtGrp"></div></div><div class="card" id="chAllCard" style="display:none"><h2>Все 120 000 пар: как модели прогнозируют</h2><p class="muted">Ответов для 120 000 пар нет — ошибку здесь посчитать нельзя (она только на 2 000 val-парах). Сравниваем сами прогнозы: уровень, долю пар, где за 2 месяца наберётся min_pack, и насколько модель расходится со Смесью 1+2 по прогнозу и по категории.</p><div id="chAllTab"></div><h2 style="margin-top:14px">По товарным группам</h2><div id="chAllGrp"></div></div><div class="card" id="planCmpCard" style="display:none"><h2>Планы финалистов: что меняется в plan.csv</h2><p class="muted">Каждая модель обучена на всех 2 000 val-парах и прогнозирует все 120 000 пар; план строится одним и тем же кодом (solution.write_outputs). Переключатель модели — справа вверху.</p><div id="planCmpTab"></div></div><div class="card"><h2>Финалисты по сегментам (ошибка×)</h2><p class="muted">Смесь 1+2, ёмкость × доля, смесь + FM по истории, смесь + иерархия и стартер — по группам, типам точек и новым точкам (method_checks.py).</p><div id="finSegTab"></div></div><div class="card"><h2>Сколько категорий брать</h2><p class="muted">S2 локально не считается. Две оценки на val: медиана нашего прогноза в категории и медиана ответов других val-пар той же категории. Меньше — лучше.</p><div id="catCheckTab"></div></div><div class="card"><h2>Плюсы и минусы</h2><div id="choiceCards" class="grid2"></div></div></section>
<section id="segments"><div class="card"><h2>Ошибка и смещение по сегментам</h2><p class="muted">прогноз/факт &gt;1 — завышение, &lt;1 — занижение. MAE_log1p — среднее |log1p(прогноз) − log1p(факт)|, ошибка× = exp(MAE_log1p).</p><div class="tools"><label>Модель <select id="segModel"></select></label><label>Срез <select id="segCut"></select></label></div><p class="muted">Длина полосы — MAE log1p сегмента (меньше — лучше). Цвет: красный — завышение (прогноз/факт &gt; 1,25), жёлтый — занижение (&lt; 0,8).</p><div id="segBars"></div><div id="segTab"></div></div></section>
<section id="risk"><div class="card"><h2>Пары без истории и не из val: new, do_not_sell и все 4 000 test-пар (столбец test) — прогноз, интервал, риск партии</h2><p class="muted"><b>risk_min_pack</b> — обученная (логистическая) вероятность, что за 2 месяца отгрузки не наберут min_pack; её калибровка проверена вне обучения. <b>Уверенность</b> — порог этой вероятности (&lt;0,3 высокая, &lt;0,5 средняя). low_80/high_80 — эмпирический 80% диапазон по OOF-ошибкам формата.</p><div id="riskTab"></div></div></section>
<section id="calib"><div class="grid2"><div class="card"><h2>Качество вероятностей</h2><div id="probq"></div></div><div class="card"><h2>Калибровка (OOF)</h2><div class="tools"><select id="calSel"></select></div><div id="calBars"></div><div id="calTab"></div></div></div></section>
<section id="capacity"><div class="card"><h2>Ёмкость точек по товарным группам</h2><p class="muted">raw_cap — шт./активный месяц по продаваемым SKU группы; capacity — сглаженная к медиане формата и приведённая к типичной ширине ассортимента; strength_group — сила точки относительно формата (log).</p><div id="capTab"></div></div></section>
<section id="data"><div class="card"><h2>Аудит данных</h2><div id="auditTab"></div></div><div class="card"><h2>Проверка правила «без движения» (на истории, 3 мес. назад)</h2><p class="muted">Правило применено к данным до даты на 91 день раньше конца истории; дальше смотрим, отгрузили ли отмеченным парам хотя бы min_pack за следующие 61 день.</p><div id="nomoveTab"></div></div><div class="card"><h2>Крупнейшие промахи (OOF)</h2><div id="missTab"></div></div><div class="card"><h2>Запуск</h2><pre id="info"></pre></div></section>
</main>
<script>
const D=__DATA__;
function unpack(T){if(!T||!T.dicts)return T;const ent=Object.entries(T.dicts);for(const r of T.rows)for(const [i,d] of ent)r[i]=r[i]<0?null:d[r[i]];delete T.dicts;return T}
if(D.variants){const keys=Object.keys(D.variants);let mv=localStorage.getItem("teamA_model");if(!D.variants[mv])mv=keys[0];Object.assign(D,D.variants[mv]);
 const box=document.getElementById("modelPick");box.innerHTML=`<label class="muted">Модель для плана, прогноза и риска<br><select id="modelSel" style="font-size:15px;padding:4px 8px">${keys.map(k=>`<option${k===mv?" selected":""}>${k}</option>`).join("")}</select></label>`;
 document.getElementById("modelSel").onchange=e=>{localStorage.setItem("teamA_model",e.target.value);location.reload()};}
unpack(D.risk);unpack(D.current);
const tabs=[["rep","План ТП"],["models","Модели"],["choice","Выбор модели"],["segments","Сегменты"],["risk","Прогноз и риск"],["calib","Калибровка"],["capacity","Ёмкость"],["data","Данные"]];
if(D.variants&&document.getElementById("pairs"))tabs.splice(5,0,["pairs","Все 120 000 пар"]);
const nav=document.getElementById("nav");
tabs.forEach(([id,t],i)=>{const b=document.createElement("button");b.textContent=t;b.onclick=()=>{document.querySelectorAll("nav button").forEach(x=>x.classList.remove("on"));document.querySelectorAll("section").forEach(x=>x.classList.remove("on"));b.classList.add("on");document.getElementById(id).classList.add("on");if(id==="pairs"){const f=document.getElementById("pairsFrame");if(!f.srcdoc)f.srcdoc=document.getElementById("pairsDoc").textContent.replace(/<\\\/script/g,"<\/script")}};nav.appendChild(b);if(i==0)b.click()});
const fmt=v=>v===null?"":typeof v==="number"?(Math.abs(v)>=1000?v.toLocaleString("ru-RU",{maximumFractionDigits:0}):v.toLocaleString("ru-RU",{maximumFractionDigits:3})):String(v);
function table(el,T,opt={}){el=typeof el==="string"?document.getElementById(el):el;el.innerHTML="";const tools=document.createElement("div");tools.className="tools";
 const q=document.createElement("input");q.placeholder="Поиск по таблице…";q.size=34;tools.appendChild(q);const cnt=document.createElement("span");cnt.className="muted";tools.appendChild(cnt);
 let colSel=null;if(opt.colFilter){colSel=document.createElement("select");colSel.innerHTML='<option value="-1">во всех столбцах</option>'+T.cols.map((c,i)=>`<option value="${i}">${c}</option>`).join("");tools.appendChild(colSel)}
 el.appendChild(tools);const w=document.createElement("div");w.className="wrap";el.appendChild(w);let rows=T.rows,sortI=-1,asc=true;const lim=opt.limit||500;
 function draw(){const s=q.value.trim().toLowerCase();const ci=colSel?+colSel.value:-1;let r=s?rows.filter(x=>(ci<0?x:[x[ci]]).some(v=>v!==null&&String(v).toLowerCase().includes(s))):rows;
  if(sortI>=0){r=[...r].sort((a,b)=>{const x=a[sortI],y=b[sortI];if(x===y)return 0;if(x===null)return 1;if(y===null)return -1;return (x<y?-1:1)*(asc?1:-1)})}
  cnt.textContent=`строк: ${r.length}${r.length>lim?` (показаны первые ${lim})`:""}`;
  w.innerHTML="<table><thead><tr>"+T.cols.map((c,i)=>`<th data-i="${i}">${c}${i===sortI?(asc?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>"+r.slice(0,lim).map(x=>"<tr>"+x.map((v,i)=>{const c=T.cols[i];if(c==="action")return `<td><span class="pill ${v}">${v}</span></td>`;return `<td class="${typeof v==="number"?"n":""}">${fmt(v)}</td>`}).join("")+"</tr>").join("")+"</tbody></table>";
  w.querySelectorAll("th").forEach(th=>th.onclick=()=>{const i=+th.dataset.i;if(sortI===i)asc=!asc;else{sortI=i;asc=true}draw()})}
 q.oninput=draw;if(colSel)colSel.onchange=draw;draw();return {set:(r)=>{rows=r;draw()}}}
function bars(el,items,max,f=fmt){el=document.getElementById(el);el.innerHTML=items.map(([l,v,c])=>`<div class="bar"><div class="lab">${l}</div><div class="track"><div class="fill" style="width:${Math.max(0,Math.min(100,100*v/max))}%;background:${c||"var(--acc)"}"></div></div><div class="val">${f(v)}</div></div>`).join("")}
const col=(T,n)=>T.cols.indexOf(n);
// models
const M=D.models,iN=col(M,"модель"),iE=col(M,"ошибка×"),iF=col(M,"доля провалов,%");
const best=M.rows.find(r=>r[iN].includes("текущая"))||M.rows[0],starter=M.rows.find(r=>r[iN].startsWith("Стартер"));
document.getElementById("kpis").innerHTML=[["Выбранная модель",best[iN]],["Ошибка× выбранной",fmt(best[iE])],["Проверено моделей",M.rows.length],["Ошибка× стартера",fmt(starter[iE])],["Провалы партии выбранной, %",fmt(best[iF])],["Провалы партии стартера, %",fmt(starter[iF])],["Время запуска, с",D.info.runtime_sec]].map(([a,b])=>`<div class="kpi"><span>${a}</span><b>${b}</b></div>`).join("");
bars("modelBars",M.rows.map(r=>[r[iN],r[iE],r[iN].startsWith("Стартер")?"#999":r[iN].includes("текущая")?"var(--good)":r[iN].includes("без")?"#b9a36a":"var(--acc)"]),Math.max(...M.rows.map(r=>r[iE])));
table("modelTab",M);
// segments
const S=D.segments,sm=document.getElementById("segModel"),sc=document.getElementById("segCut");
[...new Set(S.rows.map(r=>r[0]))].forEach(m=>sm.add(new Option(m,m)));[...new Set(S.rows.map(r=>r[1]))].forEach(m=>sc.add(new Option(m,m)));
const segT=table("segTab",S);function segDraw(){const r=S.rows.filter(x=>x[0]===sm.value&&x[1]===sc.value);const ie=col(S,"ошибка×"),im=col(S,"MAE_log1p"),ib=col(S,"прогноз/факт"),inn=col(S,"n");
 bars("segBars",r.map(x=>[`${x[2]} (n=${x[inn]}) · ошибка× ${fmt(x[ie])} · прогноз/факт ${fmt(x[ib])}`,x[im],x[ib]>1.25?"var(--bad)":x[ib]<0.8?"var(--mid)":"var(--acc)"]),Math.max(...r.map(x=>x[im])),v=>"MAE "+fmt(v));segT.set(S.rows.filter(x=>x[1]===sc.value))}
sm.value="Смесь 1+2 (текущая)";sm.onchange=segDraw;sc.onchange=segDraw;segDraw();
// risk
table("riskTab",D.risk,{colFilter:true,limit:400});
// calibration
table("probq",D.probq);const C=D.calibration,cs=document.getElementById("calSel");[...new Set(C.rows.map(r=>r[0]))].forEach(m=>cs.add(new Option(m,m)));
const calT=table("calTab",C);function calDraw(){const r=C.rows.filter(x=>x[0]===cs.value);const ip=col(C,"predicted"),io=col(C,"observed"),inn=col(C,"n");
 document.getElementById("calBars").innerHTML=r.map(x=>`<div class="bar"><div class="lab">прогноз ${fmt(x[ip])} · n=${x[inn]}</div><div class="track"><div class="fill" style="width:${100*x[io]}%"></div><div style="position:absolute;top:-2px;bottom:-2px;left:${100*x[ip]}%;width:2px;background:var(--bad)"></div></div><div class="val">факт ${fmt(x[io])}</div></div>`).join("")+'<p class="muted">Синяя полоса — наблюдаемая доля, красная черта — предсказанная вероятность. Совпадение = хорошая калибровка.</p>';calT.set(r)}
cs.onchange=calDraw;calDraw();
table("capTab",D.capacity,{colFilter:true,limit:400});table("auditTab",D.audit);table("choiceTab",D.short);if(D.finSeg)table("finSegTab",D.finSeg);if(D.bt){for(const pre of ["ch","md"]){document.getElementById(pre+"BtCard").style.display="";table(pre+"BtTab",D.bt);table(pre+"BtGrp",D.btGrp)}}if(D.allCmp){for(const pre of ["ch","md"]){document.getElementById(pre+"AllCard").style.display="";table(pre+"AllTab",D.allCmp);table(pre+"AllGrp",D.allGrp)}}if(D.planCompare){document.getElementById("planCmpCard").style.display="";table("planCmpTab",D.planCompare)}if(D.catCheck)table("catCheckTab",D.catCheck);table("choiceFolds",D.shortFolds);{const C=D.short,ie=col(C,"оценка S3, млн ₸"),il=col(C,"модель");bars("choiceBars",C.rows.map(x=>[x[il]+" · ошибка× "+fmt(x[col(C,"ошибка×")])+" · провалы "+x[col(C,"провалы партии,%")].toFixed(1).replace(".",",")+"%",x[ie],x[col(C,"вывод")]==="рекомендация Claude"?"var(--good)":"var(--acc)"]),Math.max(...C.rows.map(x=>x[ie])),v=>"S3 "+fmt(v))}
document.getElementById("choiceCards").innerHTML=D.shortCards.map(c=>`<div class="card"><h2>${c.label} <span class="muted">— ${c.verdict}</span></h2><b>Плюсы</b><ul>${c.pros.map(x=>`<li>${x}</li>`).join("")}</ul><b>Минусы</b><ul>${c.cons.map(x=>`<li>${x}</li>`).join("")}</ul></div>`).join("");
table("nomoveTab",D.nomove);table("missTab",D.misses);
document.getElementById("info").textContent=JSON.stringify(D.info,null,1);
// rep view
const rs=document.getElementById("repSel");D.reps.forEach(r=>rs.add(new Option(`${r.id} · ${r.name} (${r.sv})`,r.id)));
const R=D.risk,ir=col(R,"rep_id"),ia=col(R,"action"),irk=col(R,"risk_min_pack"),iam=col(R,"amount_kzt");const Cu=D.current,icr=col(Cu,"rep_id"),icam=col(Cu,"amount_kzt");
const order={"new":0,"do_not_sell":1,"reserve":2};
const rT=table("repRisk",{cols:R.cols,rows:[]},{colFilter:true,limit:300}),cT=table("repCur",{cols:Cu.cols,rows:[]},{colFilter:true,limit:300});
function repDraw(){const id=rs.value;const rr=R.rows.filter(x=>x[ir]===id).sort((a,b)=>order[a[ia]]-order[b[ia]]||a[irk]-b[irk]);const cc=Cu.rows.filter(x=>x[icr]===id);
 const nw=rr.filter(x=>x[ia]==="new");const sum=(a,i)=>a.reduce((s,x)=>s+(x[i]||0),0);
 document.getElementById("repKpis").innerHTML=[["Текущих позиций",cc.filter(x=>x[col(Cu,"action")]==="current").length],["Выручка текущих, ₸/мес",fmt(sum(cc.filter(x=>x[col(Cu,"action")]==="current"),icam))],["Новых постановок",nw.length],["Ожид. выручка новых, ₸/мес",fmt(sum(nw,iam))],["Средний риск партии новых",nw.length?fmt(sum(nw,irk)/nw.length):"—"],["do_not_sell (новые пары)",rr.filter(x=>x[ia]==="do_not_sell").length],["Без движения (текущие)",cc.filter(x=>x[col(Cu,"action")]==="do_not_sell").length]].map(([a,b])=>`<div class="kpi"><span>${a}</span><b>${b}</b></div>`).join("");
 rT.set(rr);cT.set(cc)}
rs.onchange=repDraw;repDraw();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=A / "review")
    ap.add_argument("--submission", type=Path, default=A / "submission")
    ap.add_argument("--out", type=Path, default=A / "review" / "visualization.html")
    ap.add_argument("--finalists", action="store_true", help="only the 5 finalist models -> visualization_finalists.html")
    a = ap.parse_args()
    if a.finalists:
        global ONLY
        ONLY = FINALISTS
        if a.out == A / "review" / "visualization.html":
            a.out = A / "review" / "visualization_finalists.html"
    build(a.data, a.review, a.submission, a.out)


if __name__ == "__main__":
    main()
