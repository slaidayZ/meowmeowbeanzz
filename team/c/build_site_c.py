"""Статический сайт по части В (прогноз units/month для новых постановок + план ТП).

Запуск:  python team/c/build_site_c.py --data data
Пишет:   team/c/review/site/index.html  (один файл, данные встроены JSON, график — Chart.js с CDN).
review/ в .gitignore: в сайте есть идентификаторы точек, наружу его отдавать нельзя.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "team" / "common"))
from base_clean import load_clean  # noqa: E402
from evaluate import load as ev_load, metrics as ev_metrics, batch_risk  # noqa: E402

REV = HERE / "review"
SUB = HERE / "submission"
MODELS = [("starter", "starter_clean.csv", "Стартер (очищ.)"),
          ("v1", "oof_v1_rule.csv", "v1 правило"),
          ("v2", "oof_v2_profile.csv", "v2 профиль"),
          ("v3", "oof_v3_mf.csv", "v3 MF"),
          ("v4", "oof_v4_knn.csv", "v4 kNN"),
          ("v5", "oof_v5_stack.csv", "v5 стек"),
          ("v6", "oof_v6_v4_formula.csv", "v6 v4 + формула")]
CARDS = {
    "starter": ("Базовый стартер на очищенных данных (team/common/starter_clean.py).",
                "Темп по истории отгрузок без поправки на перекос выбора: завышает в 1,37 раза."),
    "v1": ("Правило: медиана ln(1+q) стоящих пар товар × сегмент (тип, сети отдельно) × locality плюс медианный log-сдвиг по группе товаров.",
           "Темп считается с учётом ритма упаковок и сезона; пара с одной партией без повтора — цензура (0,5 границы)."),
    "v2": ("Профиль точки: ln(1+q) = μ[товар, сегмент] + b[точка] (ALS с ridge), плюс профиль и ритм точки, ridge на val.",
           "Остаток точки в группе, доли групп, оборот, число SKU, интервал между заказами, доля пар без движения."),
    "v3": ("v2 + ALS-факторы ранга 2/4/8 на остатках матрицы точка × товар (только наблюдённые клетки).", ""),
    "v4": ("v2 + kNN: остаток товара у 30/100 самых похожих точек сегмента + item-kNN (товары, которые «ходят вместе»).", ""),
    "v6": ("80% v4 + 20% структурной формулы ln(1+q) = μ[товар] + β·s[точка] + a[тип × группа] + a[locality × группа] + a[район × группа] + сдвиг перекоса по группе. Финальный, пишет oof.csv.",
           "Формула обучена на темпе стоящих пар; на val калибруются только β и сдвиг по группе."),
    "v5": ("Стек: все признаки, 0,5 · ridge + 0,5 · бустинг с L1-потерей (прогноз — медиана). Лучший на dev, но на holdout не подтвердился — в финал не взят.", ""),
}
MISS_REASON = {
    ("O1762", "S34"): "Магазин открыт 9 ноября: три недели истории и стартовая партия читаются как высокий темп (цензура при T < 1 мес.).",
    ("O2080", "S39"): "Точка с сильными кормами, но премиальный влажный корм там не продаётся: другая аудитория (цена).",
    ("O0467", "S36"): "Маленькая история (8 SKU), из кормов только сухой для кошек: собачью аудиторию ничто не выдаёт.",
}
ISSUES = [
    ("Полные дубли (все 7 полей)", "флаг is_dup, из продаж исключены"),
    ("Лишняя цифра в штуках (x10)", "исправляем: units = units // 10, исходное в units_raw"),
    ("Штуки 0–2 при большой сумме", "только помечаем (qty_suspect), оценка по сумме в units_est"),
    ("Возвраты", "флаг is_return, в продажи не входят"),
    ("Очень крупные отгрузки (≥ 99,9-го перцентиля)", "реальные, флаг is_big"),
    ("area_m2 пропущена", "флаг area_missing, медиана по типу в area_m2_imp"),
    ("checkouts пропущены", "флаг checkouts_missing, медиана по типу"),
    ("Точки с opened_at (новые)", "это не пропуск: флаг is_new_outlet"),
]


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def rl(a, n=2):
    return [r(v, n) for v in a]


def vc(s, top=None):
    v = s.value_counts()
    if top:
        v = v.head(top)
    return {"labels": [str(i) for i in v.index], "values": [int(x) for x in v.values]}


def build(data: Path) -> dict:
    t0 = time.time()
    raw = pd.read_csv(data / "shipments.csv", encoding="utf-8-sig")
    outlets_raw = pd.read_csv(data / "outlets.csv", encoding="utf-8-sig")
    skus = pd.read_csv(data / "skus.csv", encoding="utf-8-sig")
    reps = pd.read_csv(data / "reps.csv", encoding="utf-8-sig")
    val = pd.read_csv(data / "val_pairs.csv", encoding="utf-8-sig")
    test = pd.read_csv(data / "test_pairs.csv", encoding="utf-8-sig")
    ship, outl = load_clean(str(data))
    sales = ship[ship.is_sale].merge(skus[["sku_id", "group", "price_kzt"]], on="sku_id")
    outl = outl.copy()
    outl["seg"] = np.where(outl.is_key_account == 1, "сеть (KA)", outl.type)
    g_order = list(dict.fromkeys(skus.group))
    D: dict = {"groups": g_order}

    # ---------- 1. Данные ----------
    d: dict = {}
    d["sizes"] = {"shipments": len(raw), "outlets": len(outlets_raw), "skus": len(skus), "reps": len(reps),
                  "val": len(val), "test": len(test), "period": f"{raw.date.min()} … {raw.date.max()}"}
    d["by_type"] = vc(outl.type)
    d["by_loc"] = vc(outl.locality)
    d["by_district"] = vc(outl.district)
    d["ka"] = {"ka": int(outl.is_key_account.sum()), "new": int(outl.is_new_outlet.sum()), "all": len(outl),
               "area_missing": int(outl.area_missing.sum()), "chk_missing": int(outl.checkouts_missing.sum())}
    a = outl.area_m2.dropna()
    edges = [0, 10, 20, 30, 50, 80, 120, 200, 400, 800, 1e9]
    labs = ["<10", "10–20", "20–30", "30–50", "50–80", "80–120", "120–200", "200–400", "400–800", "800+"]
    d["area"] = {"labels": labs, "values": [int(x) for x in pd.cut(a, edges, right=False).value_counts().sort_index().values],
                 "median": r(a.median(), 0), "p90": r(a.quantile(.9), 0), "max": r(a.max(), 0)}
    ts = sales.groupby("sku_id").agg(units=("units", "sum"), kzt=("amount_kzt", "sum"), outlets=("outlet_id", "nunique"))
    sk = skus.join(ts, on="sku_id")
    d["skus"] = [[x.sku_id, x.name, x.group, int(x.price_kzt), r(x.weight_kg, 3), int(x.min_pack), int(x.units), int(x.kzt), int(x.outlets)]
                 for x in sk.itertuples()]
    d["sku_group"] = vc(skus.group)
    rp = outl.groupby("rep_id").size().rename("n").to_frame().join(reps.set_index("rep_id")).reset_index()
    d["reps"] = [[x.rep_id, x.rep_name, x.supervisor_id, int(x.n)] for x in rp.itertuples()]
    sv = rp.groupby("supervisor_id").agg(reps=("rep_id", "count"), outlets=("n", "sum")).reset_index()
    d["sv"] = [[x.supervisor_id, int(x.reps), int(x.outlets)] for x in sv.itertuples()]
    months = sorted(sales.month.unique())
    mg_u = sales.pivot_table(index="month", columns="group", values="units", aggfunc="sum").reindex(months)[g_order].fillna(0)
    mg_k = sales.pivot_table(index="month", columns="group", values="amount_kzt", aggfunc="sum").reindex(months)[g_order].fillna(0)
    d["months"] = months
    d["m_units"] = {g: [int(v) for v in mg_u[g]] for g in g_order}
    d["m_kzt"] = {g: [round(v / 1e6, 1) for v in mg_k[g]] for g in g_order}
    d["m_seas"] = {g: rl(mg_u[g] / mg_u[g].mean(), 3) for g in g_order}
    # ритм заказов: интервалы между разными датами отгрузок одной пары
    s2 = sales[["outlet_id", "sku_id", "date", "group"]].drop_duplicates(["outlet_id", "sku_id", "date"]).copy()
    s2["d"] = pd.to_datetime(s2.date)
    s2 = s2.sort_values(["outlet_id", "sku_id", "d"])
    same = (s2.outlet_id.values[1:] == s2.outlet_id.values[:-1]) & (s2.sku_id.values[1:] == s2.sku_id.values[:-1])
    iv = (s2.d.values[1:] - s2.d.values[:-1]).astype("timedelta64[D]").astype(int)[same]
    ivg = s2.group.values[1:][same]
    iv_s = pd.Series(iv)
    cnt = iv_s.clip(upper=61).value_counts().sort_index()
    d["rhythm"] = {"labels": [str(i) if i < 61 else "61+" for i in cnt.index], "values": [int(v) for v in cnt.values],
                   "median": r(iv_s.median(), 0), "p90": r(iv_s.quantile(.9), 0), "n": int(len(iv)),
                   "share7_14_21": r(100 * iv_s.isin([7, 14, 21]).mean(), 1)}
    d["rhythm_grp"] = {g: r(np.median(iv[ivg == g]), 0) for g in g_order}
    # val/test состав
    sg = skus.set_index("sku_id").group
    ot = outl.set_index("outlet_id")
    comp = {}
    for nm, df in (("val", val), ("test", test)):
        o = ot.loc[df.outlet_id]
        comp[nm] = {"group": df.sku_id.map(sg).value_counts().reindex(g_order).fillna(0).astype(int).tolist(),
                    "seg": o.seg.value_counts().to_dict(), "new": int(o.is_new_outlet.sum()),
                    "n_outlets": int(df.outlet_id.nunique())}
    segs = sorted(set(comp["val"]["seg"]) | set(comp["test"]["seg"]))
    d["comp"] = {"segs": segs, "val_seg": [comp["val"]["seg"].get(s, 0) for s in segs],
                 "test_seg": [comp["test"]["seg"].get(s, 0) for s in segs],
                 "val_group": comp["val"]["group"], "test_group": comp["test"]["group"],
                 "val_new": comp["val"]["new"], "test_new": comp["test"]["new"],
                 "val_o": comp["val"]["n_outlets"], "test_o": comp["test"]["n_outlets"],
                 "overlap": len(set(val.outlet_id) & set(test.outlet_id))}
    D["data"] = d

    # ---------- 2. Очистка ----------
    c: dict = {}
    c["counts"] = [int(ship.is_dup.sum()), int(ship.qty_fixed.sum()), int(ship.qty_suspect.sum()),
                   int(ship.is_return.sum()), int(ship.is_big.sum()), int(outl.area_missing.sum()),
                   int(outl.checkouts_missing.sum()), int(outl.is_new_outlet.sum())]
    c["issues"] = [[a_, c["counts"][i], b_] for i, (a_, b_) in enumerate(ISSUES)]
    raw_m = raw.assign(month=raw.date.str[:7]).groupby("month").agg(units=("units", "sum"), kzt=("amount_kzt", "sum"))
    cl_m = sales.groupby("month").agg(units=("units", "sum"), kzt=("amount_kzt", "sum"))
    ret = ship[ship.is_return].groupby("month").agg(n=("units", "size"), units=("units", lambda x: -int(x.sum())))
    c["months"] = months
    c["raw_units"] = [int(raw_m.units.get(m, 0)) for m in months]
    c["clean_units"] = [int(cl_m.units.get(m, 0)) for m in months]
    c["raw_kzt"] = [round(raw_m.kzt.get(m, 0) / 1e6, 1) for m in months]
    c["clean_kzt"] = [round(cl_m.kzt.get(m, 0) / 1e6, 1) for m in months]
    c["ret_units"] = [int(ret.units.get(m, 0)) for m in months]
    c["ret_n"] = [int(ret.n.get(m, 0)) for m in months]
    fx = ship[ship.qty_fixed].sample(10, random_state=1)
    c["x10"] = [[x.doc_id, x.outlet_id, x.sku_id, int(x.units_raw), int(x.units), int(x.amount_kzt), r(x.price_ratio, 3)] for x in fx.itertuples()]
    dp = ship[ship.is_dup].sample(8, random_state=1)
    c["dups"] = [[x.doc_id, x.date, x.outlet_id, x.sku_id, int(x.units), int(x.amount_kzt)] for x in dp.itertuples()]
    c["dup_units"] = int(ship[ship.is_dup].units.sum())
    c["ret_total"] = {"n": int(ship.is_return.sum()), "units": -int(ship[ship.is_return].units.sum()),
                      "kzt": round(-ship[ship.is_return].amount_kzt.sum() / 1e6, 1)}
    c["ret_grp"] = vc(ship[ship.is_return].merge(skus[["sku_id", "group"]], on="sku_id").group)
    sus = ship[ship.qty_suspect & ~ship.is_return]
    c["suspect"] = [[x.doc_id, x.outlet_id, x.sku_id, int(x.units), int(x.amount_kzt), r(x.units_est, 0)] for x in sus.sample(min(8, len(sus)), random_state=1).itertuples()]
    D["clean"] = c

    # ---------- 3. Модели ----------
    cmp_ = pd.read_csv(REV / "compare.csv", encoding="utf-8-sig").set_index("вариант")
    m: dict = {"cards": [], "scatter": {}, "resid": {}, "folds": {}}
    key = {"v1": "v1_rule", "v2": "v2_profile", "v3": "v3_mf", "v4": "v4_knn", "v5": "v5_stack", "v6": "v6_v4_formula"}
    bins = np.arange(-3.5, 3.76, 0.25)
    for k, fn, title in MODELS:
        df = ev_load(data, REV / fn)
        mt = ev_metrics(df.pred, df.units_per_month)
        br = batch_risk(df)
        fe = {int(f): ev_metrics(g.pred, g.units_per_month)["ошибка×"] for f, g in df.groupby("fold")}
        row = {"k": k, "title": title, "err": mt["ошибка×"], "wape": mt["WAPE,%"], "w30": mt["в±30%,%"],
               "pf": mt["прогноз/факт"], "fail": br["доля провалов,%"], "picked": br["прошли бы в план"],
               "folds": [fe[i] for i in sorted(fe)], "std": float(np.std(list(fe.values()))),
               "what": CARDS[k][0], "note": CARDS[k][1]}
        row["best"] = bool(k in key and "финальный" in cmp_.columns and bool(cmp_.loc[key[k], "финальный"]))
        if k in key:
            cr = cmp_.loc[key[k]]
            row["std"] = float(cr["std по фолдам"])
            row["sec"] = float(cr["сек"])
        m["cards"].append(row)
        # scatter + residuals
        y1 = (df.units_per_month.values + 1)
        p1 = (df.pred.values + 1)
        m["scatter"][k] = [[r(a_, 2), r(b_, 2)] for a_, b_ in zip(y1, p1)]
        res = np.log(p1 / y1)
        h, _ = np.histogram(np.clip(res, bins[0], bins[-1] - 1e-9), bins=bins)
        m["resid"][k] = [int(v) for v in h]
    m["resid_labels"] = [f"{b:.2f}" for b in bins[:-1]]
    fi = pd.read_csv(REV / "feature_importance.csv", encoding="utf-8-sig")
    fi.columns = ["f", "c"]
    fi = fi.reindex(fi.c.abs().sort_values(ascending=False).index).head(20)
    m["fi"] = [[x.f, r(x.c, 3)] for x in fi.itertuples()]
    D["models"] = m

    # ---------- 4. Сравнение ----------
    cm: dict = {}
    cm["compare"] = [[k_, r(x["ошибка×"], 3), r(x["WAPE,%"], 1), r(x["в±30%,%"], 1), r(x["прогноз/факт"], 3), r(x["std по фолдам"], 3), x["что"]]
                     for k_, x in cmp_.iterrows()]
    cuts = {}
    for nm in ["cut_group", "cut_seg", "cut_locality", "cut_sku_id", "cut_новая_точка"]:
        t = pd.read_csv(REV / f"{nm}.csv", encoding="utf-8-sig")
        t = t.rename(columns={t.columns[0]: "k"})
        cols = [c_ for c_ in t.columns if c_.startswith("v") and c_[1].isdigit()]
        cuts[nm] = {"cols": [c_.split("_")[0] for c_ in cols],
                    "rows": [[str(row["k"]), int(row["n"])] + [r(row[c_], 3) for c_ in cols] + [r(row["выигрыш похожести (v1/v4)"], 3)]
                             for _, row in t.iterrows()]}
    skn = skus.set_index("sku_id").name
    for row in cuts["cut_sku_id"]["rows"]:
        row[0] = f"{row[0]} {skn.get(row[0], '')}"
    cm["cuts"] = cuts
    sb = pd.read_csv(REV / "selection_bias.csv", encoding="utf-8-sig")
    cm["sb"] = [[x.group, r(x[1], 1), r(x[2], 1), r(x[3], 2), r(x[4], 3)] for x in sb.itertuples(index=False)]
    tm = pd.read_csv(REV / "top_misses.csv", encoding="utf-8-sig")
    miss = []
    for x in tm.itertuples():
        why = MISS_REASON.get((x.outlet_id, x.sku_id))
        if not why:
            bits = [f"группа: {x.group}"]
            if x.hist_months < 2:
                bits.append("точка новая, история < 2 мес.")
            if x.n_sku <= 10:
                bits.append(f"мало SKU в истории ({int(x.n_sku)})")
            bits.append("факт сильно выше прогноза: аудитория не видна по соседям" if x.units_per_month > x.pred
                        else "прогноз выше факта: товар здесь не пошёл")
            why = "; ".join(bits) + "."
        miss.append([x.outlet_id, x.sku_id, x.name, x.group, r(x.units_per_month, 1), r(x.pred, 1), x.seg, x.locality,
                     r(x.hist_months, 0), r(x.ln_err, 2), why])
    cm["miss"] = miss
    hh = pd.read_csv(REV / "categories_homogeneity.csv", encoding="utf-8-sig")
    cm["homog"] = [[str(x[0]), r(x[1], 3), r(x[2], 3)] for x in hh.itertuples(index=False)]
    D["compare"] = cm

    # ---------- 5. Категории ----------
    cd = pd.read_csv(SUB / "categories_desc.csv", encoding="utf-8-sig")
    D["cats"] = {"skus": [[x.sku_id, x.name, x.group] for x in skus.itertuples()],
                 "rows": [[x.category, x.sku_id, int(x.outlets), r(x.units_lo, 1), r(x.units_med, 1), r(x.units_hi, 1), x.top_type, x.example, x.phrase]
                          for x in cd.itertuples()]}

    # ---------- 6. План ТП ----------
    plan = pd.read_csv(SUB / "plan.csv", encoding="utf-8-sig")
    plan = plan.merge(skus[["sku_id", "name"]], on="sku_id", how="left")
    act = {"current": 0, "new": 1, "do_not_sell": 2}
    P = {}
    for rid, g in plan.groupby("rep_id"):
        g = g.assign(_k=g.amount_kzt.fillna(0)).sort_values("_k", ascending=False)
        P[rid] = [[x.outlet_id, x.sku_id, act[x.action], r(x.units, 1), r(x.amount_kzt, 0), r(x.kg, 1), x.reason] for x in g.itertuples()]
    ss = pd.read_csv(SUB / "supervisor_summary.csv", encoding="utf-8-sig").fillna("")
    s3 = pd.read_csv(REV / "plan_s3_simulation.csv", encoding="utf-8-sig")
    pf = pd.read_csv(REV / "plan_pfail_calibration.csv", encoding="utf-8-sig")
    dn = pd.read_csv(REV / "plan_dns_rhythm_check.csv", encoding="utf-8-sig")
    mc = pd.read_csv(REV / "plan_mean_check.csv", encoding="utf-8-sig")
    tot = plan.groupby("action").agg(n=("units", "size"), u=("units", "sum"), k=("amount_kzt", "sum"), kg=("kg", "sum"))
    D["plan"] = {"P": P, "skuname": dict(zip(skus.sku_id, skus.name)),
                 "reps": [[x.rep_id, x.rep_name, x.supervisor_id] for x in reps.itertuples()],
                 "sv_cols": list(ss.columns), "sv": ss.values.tolist(),
                 "s3": [[x[0], int(x[1]), int(x[2]), r(x[3] / 1e3, 2), r(x[4] / 1e3, 2), r(x[5] / 1e3, 2), r(x[6] / 1e3, 2), r(x[7], 2)] for x in s3.itertuples(index=False)],
                 "pf": [[str(x[0]), int(x[1]), r(x[2], 3), r(x[3], 3)] for x in pf.itertuples(index=False)],
                 "dns": [[int(x[0]), int(x[1]), int(x[2]), r(x[3], 1), r(x[4], 1)] for x in dn.itertuples(index=False)],
                 "mc": [[x[0], r(x[1], 3), r(x[2], 3)] for x in mc.itertuples(index=False)],
                 "tot": {k: [int(v.n), r(v.u, 0) if pd.notna(v.u) else None, r(v.k / 1e6, 1), r(v.kg / 1e3, 1)] for k, v in tot.iterrows()}}

    # ---------- 7. Прогноз test ----------
    fc = pd.read_csv(SUB / "forecast.csv", encoding="utf-8-sig").merge(skus[["sku_id", "group"]], on="sku_id").merge(
        outl[["outlet_id", "seg", "is_new_outlet"]], on="outlet_id")
    be = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1e9]
    bl = ["<1", "1–2", "2–4", "4–8", "8–16", "16–32", "32–64", "64–128", "128–256", "256–512", "512+"]
    dist = {}
    for g in g_order:
        h = np.histogram(fc[fc.group == g].units_per_month, bins=be)[0]
        dist[g] = [r(100 * v / h.sum(), 1) for v in h]
    vv = val.merge(skus[["sku_id", "group"]], on="sku_id")
    D["fc"] = {"labels": bl, "dist": dist, "n": len(fc),
               "grp": [[g, int((fc.group == g).sum()), r(fc[fc.group == g].units_per_month.median(), 1), r(fc[fc.group == g].units_per_month.mean(), 1),
                        r(vv[vv.group == g].units_per_month.median(), 1)] for g in g_order],
               "seg": [[s, int((fc.seg == s).sum()), r(fc[fc.seg == s].units_per_month.median(), 1), r(fc[fc.seg == s].units_per_month.mean(), 1)]
                       for s in sorted(fc.seg.unique())],
               "new": [r(fc[fc.is_new_outlet].units_per_month.median(), 1), r(fc[~fc.is_new_outlet].units_per_month.median(), 1)],
               "total": r(fc.units_per_month.sum(), 0)}

    # все модели и анализ (файлы пишет основная сессия; нет файла: раздел покажет заглушку)
    am = REV / "all_models.csv"
    if am.exists():
        t = pd.read_csv(am, encoding="utf-8-sig")
        D["allm"] = {"cols": list(t.columns), "rows": [[None if pd.isna(v) else (v if isinstance(v, str) else float(v)) for v in row] for row in t.itertuples(index=False)]}
    an = HERE / "ANALYSIS.md"
    D["analysis"] = an.read_text(encoding="utf-8") if an.exists() else ""

    # KPI
    v5 = ([x for x in m["cards"] if x.get("best")] or [x for x in m["cards"] if x["k"] == "v5"])[0]
    st = [x for x in m["cards"] if x["k"] == "starter"][0]
    s3t = s3[s3.trim == 0.05]
    ours = s3t[s3t.правило.str.startswith("EV > 0 (наше)")]["S3 итого, тыс ₸"].iloc[0] / 1e3
    stt = s3[s3.правило.str.startswith("стартер")]["S3 итого, тыс ₸"].iloc[0] / 1e3
    ours_row = s3t[s3t.правило.str.startswith("EV > 0 (наше)")].iloc[0]
    st_row = s3[s3.правило.str.startswith("стартер")].iloc[0]
    new_ids = plan[plan.action == "new"].outlet_id
    new_ka = int(new_ids.isin(outl[outl.is_key_account == 1].outlet_id).sum())
    D["kpi"] = {"n_ours": int(ours_row["постановок"]), "fail": int(ours_row["провалов партии"]), "fail_st": int(st_row["провалов партии"]),
                "new_ka": new_ka, "fin": v5["title"], "fin_k": v5["k"], "holdout": None,
                "err": v5["err"], "err_st": st["err"], "s3": r(ours, 1), "s3_st": r(stt, 1),
                "plan_new": int(tot.loc["new", "n"]), "plan_cur": int(tot.loc["current", "n"])}
    print(f"данные собраны за {time.time() - t0:.0f} с")
    return D


def js_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REV / "site" / "index.html")
    a = ap.parse_args()
    D = build(a.data)
    blob = json.dumps(D, ensure_ascii=False, separators=(",", ":"), default=js_default).replace("</", "<\\/")
    html = (HERE / "site_template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"{a.out}  {a.out.stat().st_size / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()
