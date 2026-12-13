"""Модель команды: Ками + В v4, 50/50 в ln(1+y) — прогноз, отбор new и категории.

  python team/c/team_run.py --data data --kami <папка проекта Ками> [--out team/c/team_submission] [--run-kami]

1. Запускает конвейер В (run_c.run, FINAL_VARIANT = v4) в <out>/v4/. С флагом --run-kami ещё и
   `python run.py --stage all` в папке Ками; без флага читает её готовые файлы:
     submission/forecast.csv                     4 000 test-пар
     reports/delivery/all_new_pair_forecasts.csv все пары-кандидаты (units_per_month = точечный прогноз)
     reports/models/validation_predictions.csv   OOF на val (5 частей по точкам; prediction — её ансамбль)
2. forecast.csv = expm1(0,5·ln1p(Ками) + 0,5·ln1p(В v4)).
3. plan.csv — правила plan_c (≤ 15 new на ТП, ≤ 5 сетей, свои точки, не отгружалось, не в val; EV по формуле
   организаторов), но на смеси: прогноз смеси для каждого кандидата, остатки по группам — из OOF смеси на val.
4. categories.csv — 6 ступеней + KA по потенциалу смеси, если на val однородность (S2-эмуляция) не хуже, чем у В.
5. categories_desc.csv — фраза «кто туда ходит» + подходящее правило из review/codex_final/rules_conditions.csv.
6. Проверки правил кейса, md5 файлов, время. 7. S3 на val: смесь против В v4 (5 разбиений, как final_check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import run_c  # noqa: E402
from plan_c import MAX_KA_NEW, MAX_NEW, TRIM, build_plan, pools_by_group, s3_realized, value_stats  # noqa: E402

KEY = ["outlet_id", "sku_id"]
W_KAMI = 0.5
DISAGREE = 0.7  # |ln1p(Ками) − ln1p(В)| выше — пометка в reason (смесь там лучше обеих: 2,006 против 2,071 и 2,291)
DISAGREE_TXT = "прогнозы моделей расходятся — проверить на визите"
HIST = (pd.Timestamp("2025-12-01"), pd.Timestamp("2026-11-29"))
REQUIRED = {
    "outlets.csv": ["outlet_id", "type", "area_m2", "checkouts", "district", "locality", "is_key_account", "opened_at", "rep_id"],
    "skus.csv": ["sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"],
    "reps.csv": ["rep_id", "rep_name", "supervisor_id"],
    "shipments.csv": ["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"],
    "val_pairs.csv": ["outlet_id", "sku_id", "units_per_month"],
    "test_pairs.csv": ["outlet_id", "sku_id"],
}


class InputError(SystemExit):
    pass


def check_inputs(data: Path) -> None:
    """Проверка входа до расчёта: файлы, колонки, даты, знак штук, ключи. Падает с понятным сообщением."""
    errs = []
    for f, cols in REQUIRED.items():
        if not (data / f).exists():
            errs.append(f"нет файла {data / f}")
            continue
        head = pd.read_csv(data / f, encoding="utf-8-sig", nrows=5)
        miss = [c for c in cols if c not in head.columns]
        if miss:
            errs.append(f"{f}: нет колонок {miss}")
    if errs:
        raise InputError("ОШИБКА ВХОДНЫХ ДАННЫХ:\n  " + "\n  ".join(errs))
    o, sk = read_csv(data / "outlets.csv"), read_csv(data / "skus.csv")
    sh = read_csv(data / "shipments.csv")
    d = pd.to_datetime(sh["date"], errors="coerce")
    if d.isna().any():
        errs.append(f"shipments.csv: {int(d.isna().sum())} строк с нечитаемой датой")
    bad = ((d < HIST[0]) | (d > HIST[1])).sum()
    if bad:
        errs.append(f"shipments.csv: {int(bad)} строк вне истории {HIST[0].date()}…{HIST[1].date()}")
    if not sh["doc_type"].isin(["отгрузка", "возврат"]).all():
        errs.append(f"shipments.csv: неизвестный doc_type {sorted(set(sh['doc_type']) - {'отгрузка', 'возврат'})}")
    neg = ((sh["doc_type"] == "отгрузка") & (sh["units"] < 0)).sum() + ((sh["doc_type"] == "возврат") & (sh["units"] > 0)).sum()
    if neg:
        errs.append(f"shipments.csv: {int(neg)} строк, где знак штук не соответствует doc_type")
    for f in ("val_pairs.csv", "test_pairs.csv", "shipments.csv"):
        t = read_csv(data / f) if f != "shipments.csv" else sh
        mo, ms = ~t["outlet_id"].isin(o["outlet_id"]), ~t["sku_id"].isin(sk["sku_id"])
        if mo.any() or ms.any():
            errs.append(f"{f}: точек нет в outlets {int(mo.sum())}, товаров нет в skus {int(ms.sum())}")
        if f != "shipments.csv" and t.duplicated(KEY).any():
            errs.append(f"{f}: дубли пар {int(t.duplicated(KEY).sum())}")
    if not o["rep_id"].isin(read_csv(data / "reps.csv")["rep_id"]).all():
        errs.append("outlets.csv: есть rep_id, которых нет в reps.csv")
    if errs:
        raise InputError("ОШИБКА ВХОДНЫХ ДАННЫХ:\n  " + "\n  ".join(errs))
    print(f"входные данные проверены: {len(sh)} строк отгрузок, {len(o)} точек, {len(sk)} товаров")
SEEDS = (11, 22, 33, 44, 55)


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- входы Ками
def load_kami_safe(kdir: Path, val: pd.DataFrame, test: pd.DataFrame) -> dict | None:
    try:
        return load_kami(kdir, val, test)
    except Exception as ex:  # нет файлов / сломан формат — дальше пойдём на одном В
        print(f"ВНИМАНИЕ: выходы Ками не прочитаны ({type(ex).__name__}: {ex}) — все пары считаем по В v4")
        return None


def load_kami(kdir: Path, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    fc = read_csv(kdir / "submission" / "forecast.csv")
    cand = read_csv(kdir / "reports" / "delivery" / "all_new_pair_forecasts.csv")
    vp = read_csv(kdir / "reports" / "models" / "validation_predictions.csv")
    problems = []
    fc = fc.set_index(KEY)["units_per_month"]
    ti = pd.MultiIndex.from_frame(test[KEY])
    if len(fc) != 4000 or not ti.isin(fc.index).all():
        problems.append(f"forecast Ками: {len(fc)} строк, нет {int((~ti.isin(fc.index)).sum())} test-пар")
    if fc.isna().any() or (fc < 0).any():
        problems.append("forecast Ками: пустые или отрицательные")
    cand = cand.set_index(KEY)
    if cand.index.duplicated().any():
        problems.append(f"кандидаты Ками: дубли {int(cand.index.duplicated().sum())}")
    # OOF ли validation_predictions: столбец fold, части не пересекаются по точкам, порядок как в val_pairs
    vi = pd.MultiIndex.from_frame(val[KEY])
    vp = vp.set_index(KEY).reindex(vi)
    oof_ok = "fold" in vp.columns and vp["prediction"].notna().all() and \
        vp.reset_index().groupby("outlet_id")["fold"].nunique().max() == 1
    if not oof_ok:
        problems.append("validation_predictions не похож на OOF по точкам")
    # совпадает ли test-прогноз с прогнозом кандидатов на тех же парах
    both = ti[ti.isin(cand.index)]
    diff = float(np.max(np.abs(np.log1p(fc.loc[both]) - np.log1p(cand.loc[both, "units_per_month"])))) if len(both) else np.nan
    return {"forecast": fc, "cand": cand["units_per_month"], "val_oof": vp["prediction"].to_numpy(float),
            "val_fold": vp["fold"].to_numpy(), "oof_ok": oof_ok, "problems": problems,
            "test_in_cand": int(len(both)), "test_vs_cand_max_dln": diff}


# ---------------------------------------------------------------- правила из rules_conditions → проверка на точке
def _split_and(cond: str) -> list[str]:
    masked = re.sub(r"«[^»]*»", lambda m: m.group(0).replace(" и ", " \x00 "), cond)
    return [p.replace(" \x00 ", " и ").strip() for p in masked.split(" и ")]


def condition_mask(cond: str, o: pd.DataFrame, stocked: pd.DataFrame, name2sku: dict) -> np.ndarray | None:
    """Маска точек (по o.index), где условие выполняется; None — если условие не разобрано."""
    m = np.ones(len(o), bool)
    types = set(o["type"].unique())
    for atom in _split_and(cond):
        if atom == "несетевая точка":
            m &= o["is_key_account"].to_numpy() == 0
        elif atom == "сетевая точка":
            m &= o["is_key_account"].to_numpy() == 1
        elif atom in types:
            m &= o["type"].to_numpy() == atom
        elif r := re.fullmatch(r"число касс (от|меньше) (\d+)", atom):
            v = o["checkouts_imp"].to_numpy()
            m &= v >= int(r[2]) if r[1] == "от" else v < int(r[2])
        elif r := re.fullmatch(r"площадь (от|меньше) (\d+) м²", atom):
            v = o["area_m2_imp"].to_numpy()
            m &= v >= int(r[2]) if r[1] == "от" else v < int(r[2])
        elif r := re.fullmatch(r"интервал отгрузок других товаров (от|меньше) (\d+) дн\.", atom):
            v = o["order_gap"].fillna(o["order_gap"].median()).to_numpy()
            m &= v >= int(r[2]) if r[1] == "от" else v < int(r[2])
        elif r := re.fullmatch(r"доля группы «(.+?)» в отгрузках остальных товаров (от|меньше) (\d+)%", atom):
            col = next((c for c in o.columns if c.lower() == f"sh_{r[1]}".lower()), None)
            if col is None:
                return None
            v = o[col].fillna(0).to_numpy() * 100
            m &= v >= int(r[3]) if r[2] == "от" else v < int(r[3])
        elif r := re.fullmatch(r"есть отгрузки товара «(.+?)»", atom):
            s = name2sku.get(r[1])
            if s is None:
                return None
            m &= o.index.isin(stocked.loc[stocked["sku_id"] == s, "outlet_id"])
        else:
            return None
    return m


def _n(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def category_phrases(cats: pd.Series, score: pd.Series, out: pd.DataFrame, skus: pd.DataFrame,
                     keys: pd.DataFrame, rules: pd.DataFrame | None) -> pd.DataFrame:
    o = out.set_index("outlet_id")
    cdf = cats.rename("category").reset_index()
    cdf["exp_units"] = np.expm1(score.reindex(pd.MultiIndex.from_frame(cdf[KEY])).to_numpy()).clip(0)
    sk = skus.set_index("sku_id")
    name2sku = dict(zip(skus["name"], skus["sku_id"]))
    masks = {}
    if rules is not None:
        for r in rules.itertuples():
            mk = condition_mask(r.condition, o, keys, name2sku)
            if mk is not None:
                masks[r.condition_id] = (r, pd.Series(mk, index=o.index))
    rows = []
    for (s, c), d in cdf.groupby(["sku_id", "category"], sort=True):
        ka = c.endswith("_KA")
        base_ids = o.index[o["is_key_account"] == (1 if ka else 0)]
        mem = o.loc[d["outlet_id"]]
        base = o.loc[base_ids]
        tier = c.split("_")[1]
        lo, med, hi = (float(np.quantile(d["exp_units"], q)) for q in (0.1, 0.5, 0.9))
        parts = []
        if not ka:
            tsh, tbs = mem["type"].value_counts(normalize=True), base["type"].value_counts(normalize=True)
            top = tsh.index[0]
            parts.append(f"чаще всего {top} {100 * tsh.iloc[0]:.0f}% (в целом {100 * tbs.get(top, 0):.0f}%)")
            lift = (tsh / tbs.reindex(tsh.index)).where(tsh >= 0.15).dropna()
            lift = lift.drop(top, errors="ignore")
            if len(lift) and lift.max() >= 1.5:
                t2 = lift.idxmax()
                parts.append(f"{t2} в {_n(lift.max())} раза чаще среднего")
            lsh, lbs = mem["locality"].value_counts(normalize=True), base["locality"].value_counts(normalize=True)
            ll = (lsh / lbs.reindex(lsh.index)).where(lsh >= 0.2).dropna()
            if len(ll) and ll.max() >= 1.3:
                l2 = ll.idxmax()
                parts.append(f"{l2} {100 * lsh[l2]:.0f}% (в целом {100 * lbs[l2]:.0f}%)")
        c2, b2 = (mem["checkouts_imp"] >= 2).mean(), (base["checkouts_imp"] >= 2).mean()
        if b2 > 0 and (c2 / b2 >= 1.5 or c2 / b2 <= 0.67):
            parts.append(f"2+ кассы у {100 * c2:.0f}% (в целом {100 * b2:.0f}%)")
        am, ab = mem["area_m2_imp"].median(), base["area_m2_imp"].median()
        if ab > 0 and (am / ab >= 1.3 or am / ab <= 0.77):
            parts.append(f"площадь ~{am:.0f} м² (в целом {ab:.0f})")
        gm, gb = mem["order_gap"].median(), base["order_gap"].median()
        if gm != gb and pd.notna(gm):
            parts.append(f"заказ раз в {gm:.0f} дн. (в целом {gb:.0f})")
        # правило: направление по ступени (верхние — «выше», нижние — «ниже»), подъём доли ≥ 1,3
        rule_txt, rule_id = "", ""
        if masks:
            want = "выше" if (ka or tier in ("K4", "K5", "K6")) else "ниже"
            best = None
            for cid, (r, mk) in masks.items():
                if r.sku_id != s or r.direction != want:
                    continue
                hc, hb = mk.loc[d["outlet_id"]].mean(), mk.loc[base_ids].mean()
                if hb > 0 and hc >= 0.25 and hc / hb >= 1.3 and (best is None or hc / hb > best[0]):
                    best = (hc / hb, cid, r.condition, hc, hb)
            if best:
                _, rule_id, cond, hc, hb = best
                rule_txt = f" Правило: {cond} ({100 * hc:.0f}% точек ступени против {100 * hb:.0f}% в целом)."
        nm = sk.loc[s, "name"]
        head = (f"{nm} · сети (ключевые клиенты), своя шкала: медиана {med:.0f} шт./мес." if ka else
                f"{nm} · ступень {tier[1:]} из 6: ожидаем {_n(lo)}–{_n(hi)} шт./мес. (медиана {_n(med)})")
        head = head.rstrip(".")
        phrase = head + (". Кто туда ходит: " + "; ".join(parts) + "." if parts else ".") + rule_txt
        rows.append({"category": c, "sku_id": s, "name": nm, "outlets": len(d), "units_lo": round(lo, 1),
                     "units_med": round(med, 1), "units_hi": round(hi, 1), "example": d["outlet_id"].iloc[0],
                     "rule_id": rule_id, "phrase": phrase})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S3 на val по 5 разбиениям (как final_check)
def s3_seeds(val, out, skus, rev_codex: Path) -> pd.DataFrame | None:
    vf, kd = rev_codex / "v_full.csv", rev_codex / "cache_b_full"
    if not vf.exists() or not kd.exists():
        print("нет review/codex_team (v_full.csv, cache_b_full) — S3 по разбиениям пропущен")
        return None
    v = read_csv(vf)
    v = v[v["part"] == "test"]
    o = out.set_index("outlet_id")
    sk = skus.set_index("sku_id")
    y = val["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    grp = val["sku_id"].map(sk["group"]).to_numpy()
    pack = val["sku_id"].map(sk["min_pack"]).to_numpy(float)
    price = val["sku_id"].map(sk["price_kzt"]).to_numpy(float)
    rep = val["outlet_id"].map(o["rep_id"]).to_numpy()
    ka = val["outlet_id"].map(o["is_key_account"]).to_numpy() == 1
    real, ok = s3_realized(y, pack, price)
    rows = []
    for sd in SEEDS:
        vv = v[v["seed"] == sd].sort_values("row")
        kk = []
        for k in range(5):
            f = kd / f"fold_{sd}_{k}.csv"
            t = read_csv(f)
            kk.append(t[t["fold"] == k])
        kk = pd.concat(kk).sort_values("row")
        if len(vv) != len(val) or len(kk) != len(val):
            continue
        fold = vv["fold"].to_numpy()
        assert (kk["fold"].to_numpy() == fold).all()
        L = {"В v4": np.log1p(vv["v4"].to_numpy()), "Ками": np.log1p(kk["b"].to_numpy())}
        L["Ками+В 50/50"] = W_KAMI * L["Ками"] + (1 - W_KAMI) * L["В v4"]
        for name, m in L.items():
            ev = np.zeros(len(m))
            for k in range(5):
                te = fold == k
                pools = pools_by_group(ly[~te] - m[~te], grp[~te], TRIM)
                _, _, ev[te] = value_stats(m[te], grp[te], pack[te], price[te], pools)
            d = pd.DataFrame({"rep": rep, "ka": ka, "ev": ev, "real": real, "ok": ok})
            d = d[d["ev"] > 0].sort_values("ev", ascending=False)
            d = d[~d["ka"] | (d.groupby(["rep", "ka"]).cumcount() < MAX_KA_NEW)]
            d = d.groupby("rep").head(MAX_NEW)
            rows.append({"seed": sd, "модель": name, "постановок": len(d), "провалов": int((~d["ok"]).sum()),
                         "S3_млн": d["real"].sum() / 1e6, "ожид_к_факту": d["ev"].sum() / d["real"].sum()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="папка с CSV кейса")
    ap.add_argument("--kami", type=Path, required=True, help="папка проекта Ками (xcelerate-metrix)")
    ap.add_argument("--out", type=Path, default=HERE / "team_submission")
    ap.add_argument("--run-kami", action="store_true", help="сначала запустить конвейер Ками (run.py --stage all)")
    a = ap.parse_args()
    t0 = time.time()
    out_dir, rev = a.out, a.out / "review"
    rev.mkdir(parents=True, exist_ok=True)
    times = {}

    check_inputs(a.data)
    fallback, info = [], {"kami_run": "не запускали (читаем готовые выходы)"}
    if a.run_kami:
        t = time.time()
        try:
            subprocess.run([sys.executable, "run.py", "--stage", "all"], cwd=a.kami, check=True)
            info["kami_run"] = "ok"
        except Exception as ex:
            info["kami_run"] = f"ошибка: {ex}"
            print(f"ВНИМАНИЕ: конвейер Ками упал ({ex}) — берём её готовые выходы, если есть, иначе В")
        times["Ками (run.py --stage all)"] = time.time() - t

    # ---- 1. конвейер В
    t = time.time()
    assert run_c.FINAL_VARIANT == "v4_knn", "смесь команды строится на В v4"
    R = run_c.run(a.data, out_dir / "v4")
    times["В (run_c, v4)"] = time.time() - t
    D, FG, val, test, out, skus, keys = R["D"], R["FG"], R["val"], R["test"], R["out"], R["skus"], R["keys"]
    ly, fold = R["ly"], R["fold"]
    v_oof = R["oofs"]["v4_knn"]
    v_grid = R["grid_raw"]                       # ln(1+прогноз) В для всей сетки
    v_cat_score = R["sg"]                        # то же, у стоящих пар 50/50 с историей

    # ---- Ками (с запасным вариантом: где её прогноза нет — только В, всё в fallback_report.csv)
    t = time.time()
    K = load_kami_safe(a.kami, val, test)
    times["чтение Ками"] = time.time() - t
    vidx = pd.MultiIndex.from_frame(val[KEY])
    ti = pd.MultiIndex.from_frame(test[KEY])
    e = lambda p: float(np.exp(np.mean(np.abs(p - ly))))  # noqa: E731
    if K is None:
        fallback.append({"что": "все выходы Ками", "outlet_id": "", "sku_id": "", "причина": "не прочитаны"})
        K = {"forecast": pd.Series(dtype=float), "cand": pd.Series(dtype=float),
             "val_oof": np.full(len(val), np.nan), "oof_ok": False, "problems": ["нет выходов"],
             "test_in_cand": 0, "test_vs_cand_max_dln": np.nan}
    else:
        print(f"\nКами: OOF на val = {K['oof_ok']}; test-пар среди кандидатов {K['test_in_cand']}, "
              f"макс. |Δln| test vs кандидаты {K['test_vs_cand_max_dln']:.2e}; проблемы: {K['problems'] or 'нет'}")
    k_oof = np.log1p(K["val_oof"]) if K["oof_ok"] else np.full(len(val), np.nan)
    miss_oof = ~np.isfinite(k_oof)
    for i in np.where(miss_oof)[0]:
        fallback.append({"что": "OOF на val", "outlet_id": val["outlet_id"].iloc[i], "sku_id": val["sku_id"].iloc[i],
                         "причина": "нет OOF Ками — в остатках только В"})
    b_oof = np.where(miss_oof, v_oof, W_KAMI * np.nan_to_num(k_oof) + (1 - W_KAMI) * v_oof)
    print(f"OOF на val: В v4 {e(v_oof):.4f}, Ками {e(k_oof) if not miss_oof.any() else float('nan'):.4f}, "
          f"смесь 50/50 {e(b_oof):.4f}")

    # ---- 2. forecast
    v_test = np.log1p(R["pt"])
    k_test = np.log1p(K["forecast"].reindex(ti).to_numpy(float))
    miss_t = ~np.isfinite(k_test)
    for i in np.where(miss_t)[0]:
        fallback.append({"что": "forecast test", "outlet_id": test["outlet_id"].iloc[i], "sku_id": test["sku_id"].iloc[i],
                         "причина": "нет прогноза Ками — только В"})
    b_test = np.where(miss_t, v_test, W_KAMI * np.nan_to_num(k_test) + (1 - W_KAMI) * v_test)
    dis_test = int((np.abs(np.nan_to_num(k_test, nan=0) - v_test) > DISAGREE)[~miss_t].sum())
    fc = pd.DataFrame({"outlet_id": test["outlet_id"], "sku_id": test["sku_id"],
                       "units_per_month": np.expm1(b_test).clip(0).round(3)})
    assert len(fc) == len(test)
    fc.to_csv(out_dir / "forecast.csv", index=False)

    # ---- 3. план на смеси
    b_grid = v_grid.copy()
    kc = K["cand"]
    common = kc.index.intersection(b_grid.index)
    b_grid.loc[common] = W_KAMI * np.log1p(kc.loc[common].to_numpy()) + (1 - W_KAMI) * b_grid.loc[common].to_numpy()
    dis_pairs = common[np.abs(np.log1p(kc.loc[common].to_numpy()) - v_grid.loc[common].to_numpy()) > DISAGREE]
    shipped = pd.MultiIndex.from_frame(D["ship"][KEY].drop_duplicates())
    cand_v = b_grid.index[~b_grid.index.isin(shipped) & ~b_grid.index.isin(vidx)]
    only_v = cand_v[~cand_v.isin(kc.index)]
    for o_, s_ in only_v:
        fallback.append({"что": "кандидат new", "outlet_id": o_, "sku_id": s_, "причина": "нет прогноза Ками — только В"})
    extra_k = int((~kc.index.isin(cand_v)).sum())
    print(f"кандидаты: у В {len(cand_v)}, у Ками {len(kc)}; без прогноза Ками (берём только В) {len(only_v)}; "
          f"у Ками лишних (уже отгружались или val) {extra_k}; расходятся > {DISAGREE} в ln: {len(dis_pairs)}")
    if len(only_v) or miss_t.any() or miss_oof.any():
        print(f"ВНИМАНИЕ: запасной вариант (только В): test {int(miss_t.sum())}, кандидатов {len(only_v)}, "
              f"val OOF {int(miss_oof.sum())} — см. fallback_report.csv")
    t = time.time()
    build_plan(D, b_grid, b_oof, ly, fold, FG["rule"], FG["pen"], rev, out_dir)
    times["план на смеси"] = time.time() - t
    # пометка расхождения моделей в reason (new и «не ставить»)
    plan = read_csv(out_dir / "plan.csv")
    pk = pd.MultiIndex.from_frame(plan[KEY])
    mark = (plan["action"] != "current").to_numpy() & pk.isin(dis_pairs)
    plan.loc[mark, "reason"] = plan.loc[mark, "reason"] + "; " + DISAGREE_TXT
    plan.to_csv(out_dir / "plan.csv", index=False)
    dis_plan = plan[mark]["action"].value_counts().to_dict()
    dis_new = int((mark & (plan["action"] == "new").to_numpy()).sum())
    print(f"пометка «{DISAGREE_TXT}»: {int(mark.sum())} строк плана (new {dis_new}); test-пар с расхождением {dis_test}")
    pd.DataFrame(fallback, columns=["что", "outlet_id", "sku_id", "причина"]).to_csv(out_dir / "fallback_report.csv", index=False)

    # ---- 4. категории: В против смеси (S2-эмуляция на val, ступень val-пары — по OOF)
    grp = val["sku_id"].map(skus.set_index("sku_id")["group"]).to_numpy()
    b_cat_score = v_cat_score.copy()
    b_cat_score.loc[common] = b_grid.loc[common]
    # val-пары: 50/50 прогноз В (на всём val) и OOF Ками — других прогнозов Ками для них нет
    vv = v_cat_score.loc[vidx].to_numpy()
    b_cat_score.loc[vidx] = np.where(miss_oof, vv, W_KAMI * np.nan_to_num(k_oof) + (1 - W_KAMI) * vv)
    s2 = []
    for name, score, oof_val in (("В v4", v_cat_score, v_oof), ("Ками+В 50/50", b_cat_score, b_oof)):
        sc = score.copy()
        sc.loc[vidx] = oof_val
        cv = run_c.make_categories(sc, out, run_c.N_CATS).loc[vidx].to_numpy()
        err, disp, _ = run_c.category_error(cv, val["sku_id"].to_numpy(), grp, ly, fold)
        s2.append({"категории": name, "S2-эмуляция ошибка×": err, "разброс внутри×": disp})
    s2 = pd.DataFrame(s2)
    s2.to_csv(rev / "categories_s2_v4_vs_blend.csv", index=False)
    use_blend = s2.loc[1, "S2-эмуляция ошибка×"] <= s2.loc[0, "S2-эмуляция ошибка×"]
    cat_score = b_cat_score if use_blend else v_cat_score
    print("\n-- категории: S2-эмуляция на val\n" + s2.round(4).to_string(index=False) +
          f"\nберём: {'смесь' if use_blend else 'В v4'}")
    cats = run_c.make_categories(cat_score, out, run_c.N_CATS)
    cats.rename("category").reset_index().to_csv(out_dir / "categories.csv", index=False)

    # ---- 5. фразы «кто туда ходит»
    rpath = HERE / "review" / "codex_final" / "rules_conditions.csv"
    rules = read_csv(rpath) if rpath.exists() else None
    desc = category_phrases(cats, cat_score, out, skus, keys, rules)
    desc.to_csv(out_dir / "categories_desc.csv", index=False)
    print(f"categories_desc.csv: {len(desc)} категорий, с правилом {int((desc['rule_id'] != '').sum())}; пример:\n  "
          + desc[desc["sku_id"] == "S19"]["phrase"].iloc[-2])

    # ---- 7. S3 по разбиениям
    t = time.time()
    s3 = s3_seeds(val, out, skus, HERE / "review" / "codex_team")
    times["S3 по 5 разбиениям"] = time.time() - t
    if s3 is not None:
        s3.to_csv(rev / "s3_v4_vs_blend.csv", index=False)
        print("\n-- S3 на val (формула организаторов, ≤15 на ТП, ≤5 сетей), млн ₸\n" +
              s3.groupby("модель")[["S3_млн", "провалов", "постановок", "ожид_к_факту"]].agg(["mean", "std"]).round(3).to_string())

    # ---- 6. проверки
    chk = {}
    f2 = read_csv(out_dir / "forecast.csv")
    chk["forecast: 4000 пар test, без пропусков/отрицательных"] = bool(
        len(f2) == 4000 and pd.MultiIndex.from_frame(f2[KEY]).equals(ti) and f2["units_per_month"].notna().all()
        and (f2["units_per_month"] >= 0).all())
    c2 = read_csv(out_dir / "categories.csv")
    per = c2.groupby("sku_id")["category"].nunique()
    kao = set(out.loc[out["is_key_account"] == 1, "outlet_id"])
    chk["categories: 120 000 пар, без дублей, ≤ 7 на товар, сети в _KA"] = bool(
        len(c2) == 120000 and not c2.duplicated(KEY).any() and per.max() <= 7 and per.min() >= 4
        and (c2[c2["outlet_id"].isin(kao)]["category"].str.endswith("_KA")).all())
    p2 = read_csv(out_dir / "plan.csv")
    o = out.set_index("outlet_id")
    sk = skus.set_index("sku_id")
    nw = p2[p2["action"] == "new"]
    chk["plan: action ∈ {current,new,do_not_sell}, у каждой строки reason"] = bool(
        p2["action"].isin(["current", "new", "do_not_sell"]).all() and p2["reason"].notna().all())
    chk["plan: new ≤ 15 и ≤ 5 сетей на ТП, свои точки, не отгружалось, не val"] = bool(
        nw.groupby("rep_id").size().max() <= MAX_NEW
        and (nw["outlet_id"].map(o["is_key_account"]) == 1).groupby(nw["rep_id"]).sum().max() <= MAX_KA_NEW
        and (nw["outlet_id"].map(o["rep_id"]) == nw["rep_id"]).all()
        and not pd.MultiIndex.from_frame(nw[KEY]).isin(shipped).any()
        and not pd.MultiIndex.from_frame(nw[KEY]).isin(vidx).any())
    chk["plan: amount = units × цена, kg = units × вес"] = bool(
        np.allclose(p2["amount_kzt"], (p2["units"] * p2["sku_id"].map(sk["price_kzt"])).round(0), atol=0.51)
        and np.allclose(p2["kg"], (p2["units"] * p2["sku_id"].map(sk["weight_kg"])).round(3), atol=6e-4))
    for k_, v_ in chk.items():
        print(("OK   " if v_ else "FAIL ") + k_)
    assert all(chk.values()), "проверка правил кейса не прошла"
    print(f"plan: {p2['action'].value_counts().to_dict()}; new {nw['units'].sum():.0f} шт/мес, "
          f"{nw['amount_kzt'].sum() / 1e6:.2f} млн ₸/мес; сетей в new {int((nw['outlet_id'].map(o['is_key_account']) == 1).sum())}")

    files = ["forecast.csv", "categories.csv", "categories_desc.csv", "plan.csv", "supervisor_summary.csv"]
    sums = pd.DataFrame({"файл": files, "md5": [md5(out_dir / f) for f in files]})
    sums.to_csv(rev / "md5.csv", index=False)
    times["всего"] = time.time() - t0
    print("\n-- md5\n" + sums.to_string(index=False))
    print("\n-- время, с\n" + "\n".join(f"  {k}: {v:.0f}" for k, v in times.items()))
    import scipy
    import sklearn
    fb = pd.DataFrame(fallback, columns=["что"])
    info.update({
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
        "seed": run_c.SEED, "final_variant_v": run_c.FINAL_VARIANT, "w_kami": W_KAMI,
        "kami_dir": str(a.kami), "kami_oof_ok": bool(K["oof_ok"]), "kami_problems": K["problems"],
        "timings_s": {k: round(v, 1) for k, v in times.items()},
        "md5": dict(zip(sums["файл"], sums["md5"])),
        "fallback_counts": fb["что"].value_counts().to_dict(),
        "disagreement": {"threshold_ln": DISAGREE, "test_pairs": dis_test, "candidate_pairs": int(len(dis_pairs)),
                         "plan_rows": {k: int(v) for k, v in dis_plan.items()}},
        "s2": s2.round(4).to_dict("records"),
        "s3_mean_mln": (s3.groupby("модель")["S3_млн"].mean().round(3).to_dict() if s3 is not None else None),
        "checks": chk,
    })
    (out_dir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run_info.json, fallback_report.csv записаны в {out_dir}")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
