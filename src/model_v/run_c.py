"""В · «Решения ТП»: прогноз units_per_month для новой постановки через похожие точки.

  python src/model_v/run_c.py --data data            # ~2–3 мин, seed фиксирован

Пишет:
  src/model_v/review/oof.csv            OOF финального варианта (FINAL_VARIANT) (5 фолдов по магазинам, src/common/folds.py)
  src/model_v/review/oof_<вариант>.csv  OOF каждого варианта — для evaluate.py
  src/model_v/review/*.csv              разрезы ошибок, промахи, перекос выбора, однородность категорий
  src/model_v/submission/forecast.csv   4 000 test-пар (модель на всех 2 000 val)
  src/model_v/submission/categories.csv outlet_id, sku_id, category (все 3000 × 40) + categories_desc.csv
  src/model_v/submission/plan.csv       rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason
  src/model_v/submission/supervisor_summary.csv  сводка по супервайзерам

Правило OOF: признаки строятся только из истории отгрузок (ответов val там нет); всё, что учится
на ответах val (калибровка сдвига, ridge, бустинг), для части k учится на остальных четырёх частях.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from features_c import build, set_rate  # noqa: E402
from folds import fold_of  # noqa: E402
from models_c import SEED, Formula, calib_fit, pair_features  # noqa: E402
from plan_c import build_plan  # noqa: E402

warnings.filterwarnings("ignore")
KEY = ["outlet_id", "sku_id"]
# Финальный вариант выбран по протоколу dev/holdout (experiments_c.py, README «Проверка улучшений»):
# v5 лучше v4 на dev во всех 4 разбиениях (−0,03), но на holdout не лучше (1,644 против 1,642) —
# по правилу приёмки остаёмся на более простом v4.
# Затем (formula_c.py, README «Формулы вместо ML») принята смесь 80% v4 + 20% структурной формулы:
# выигрыш маленький, но стабильный (3/3 разбиений dev: 0,004–0,007), holdout† не хуже (1,624 против 1,642).
FINAL_VARIANT = "v4_knn"  # v6 (0,8·v4+0,2·формула) дал +0,001 — в пределах шума; оставлен проще v4
FORMULA_W = 0.2
FORMULA_COLS = ["formula_base", "formula_s", "group_name"]
N_CATS = 6  # категорий на товар (+ KA); выбор — по однородности на val, см. README


# ---------------------------------------------------------------- модели второго уровня (учатся на val)
def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=3.0))


def hgb():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=600, learning_rate=0.03,
                                         max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=1.0,
                                         random_state=SEED)


class Shift:
    """Калибровка перекоса выбора: медианный log-сдвиг по группе товаров (откат — общий)."""

    def __init__(self, col="mu_col", by="group"):
        self.col, self.by = col, by

    def fit(self, X, y):
        d = y - X[self.col].to_numpy()
        self.g = pd.Series(d).groupby(X[self.by].to_numpy()).median()
        self.all = float(np.median(d))
        return self

    def predict(self, X):
        return X[self.col].to_numpy() + X[self.by].map(self.g).fillna(self.all).to_numpy()


class FormulaBlend:
    """(1 − w)·v4 + w·формула; у формулы на val калибруются только β (масштаб точки) и сдвиг по группе."""

    def __init__(self, v4_cols, w=0.2):
        self.v4_cols, self.w = v4_cols, w

    @staticmethod
    def _u(X):  # cols приходят с повтором g_dead (как в v4) — убираем дубли кадра, чтобы v4 был тем же
        return X.loc[:, ~X.columns.duplicated()]

    def fit(self, X, y):
        X = self._u(X)
        self.v4 = ridge().fit(X[self.v4_cols], y)
        self.beta, self.shift = calib_fit(X["formula_base"].to_numpy(), X["formula_s"].to_numpy(), y,
                                          X["group_name"].to_numpy())
        return self

    def formula(self, X):
        return (X["formula_base"].to_numpy() + self.beta * X["formula_s"].to_numpy()
                + X["group_name"].map(self.shift).fillna(self.shift.median()).to_numpy())

    def predict(self, X):
        X = self._u(X)
        return (1 - self.w) * self.v4.predict(X[self.v4_cols]) + self.w * self.formula(X)


class Blend:
    def __init__(self, makers, w):
        self.makers, self.w = makers, w

    def fit(self, X, y):
        self.ms = [m().fit(X, y) for m in self.makers]
        return self

    def predict(self, X):
        return sum(w * m.predict(X) for w, m in zip(self.w, self.ms))


def variant_specs(F: pd.DataFrame) -> dict:
    G = [c for c in F.columns if c.startswith(("g_", "t_", "l_"))]
    prof = ["mu", "b", "nobs", "gres", "gn", "g_dead", "s_dead", "pen", "log_qtot", "log_kzt", "n_sku",
            "order_gap", "orders_per_month", "active_share", "hist_months", "new", "ka"] + \
        [c for c in F.columns if c.startswith("sh_")] + G
    allc = [c for c in F.columns if c not in ("group_name", "formula_base", "formula_s")]
    v4c = prof + ["knn30", "knn100", "sim", "item5"]
    return {
        "v1_rule": (lambda: Shift("rule", "group_name"), ["rule", "group_name"],
                    "медиана ln(1+q) стоящих пар товар×сегмент×locality, сдвиг по группе (OOF)"),
        "v2_profile": (ridge, prof, "μ[товар,сегмент] + масштаб точки b + профиль/ритм точки, ridge"),
        "v3_mf": (ridge, prof + ["uv2", "uv4", "uv8"], "v2 + ALS-факторы ранга 2/4/8 (матрица точка×товар)"),
        "v4_knn": (ridge, v4c, "v2 + kNN похожих точек + item-kNN"),
        "v5_stack": (lambda: Blend([ridge, hgb], [0.5, 0.5]), [c for c in allc],
                     "все признаки, 0,5·ridge + 0,5·бустинг (L1)"),
        "v6_v4_formula": (lambda: FormulaBlend(v4c, FORMULA_W), v4c + FORMULA_COLS,
                          "0,8·v4 + 0,2·формула μ[товар]+s[точка]+a[тип,район,locality × группа]"),
    }


def oof_predict(maker, cols, F, ly, fold):
    res = np.zeros(len(ly))
    for k in range(5):
        tr = fold != k
        m = maker().fit(F.loc[tr, cols], ly[tr])
        res[~tr] = m.predict(F.loc[~tr, cols])
    return res


def metrics(pred, y):
    pred = np.clip(pred, 0, None)
    m = y > 0
    return {"n": len(y), "ошибка×": float(np.exp(np.mean(np.abs(np.log1p(pred) - np.log1p(y))))),
            "WAPE,%": float(100 * np.abs(pred - y).sum() / y.sum()),
            "в±30%,%": float(100 * (np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()),
            "прогноз/факт": float(pred.sum() / y.sum())}


# ---------------------------------------------------------------- категории
def make_categories(score: pd.Series, out: pd.DataFrame, n: int) -> pd.Series:
    """Категория = n квантильных уровней ожидаемого потенциала товара в точке (без сетей) + KA."""
    df = score.rename("s").reset_index().merge(out[["outlet_id", "is_key_account"]], on="outlet_id")
    cat = pd.Series("", index=df.index, dtype=object)
    for s, d in df[df["is_key_account"] == 0].groupby("sku_id"):
        q = pd.qcut(d["s"].rank(method="first"), n, labels=False)
        cat.loc[d.index] = [f"{s}_K{int(v) + 1}" for v in q]
    ka = df["is_key_account"] == 1
    cat[ka] = df.loc[ka, "sku_id"] + "_KA"
    return pd.Series(cat.to_numpy(), index=pd.MultiIndex.from_frame(df[KEY]))


def category_error(cat_val: np.ndarray, sku: np.ndarray, grp: np.ndarray, ly: np.ndarray, fold: np.ndarray):
    """Эмуляция S2 на val: пара получает медиану ln(1+y) своей категории по ДРУГИМ фолдам
    (откат: та же ступень по группе товаров). Возвращает ошибку× и средний разброс внутри категории."""
    lvl = np.array([c.split("_")[1] for c in cat_val])
    pred = np.zeros(len(ly))
    for k in range(5):
        tr, te = fold != k, fold == k
        m1 = pd.Series(ly[tr]).groupby(cat_val[tr]).median()
        m2 = pd.Series(ly[tr]).groupby([grp[tr], lvl[tr]]).median()
        m3 = pd.Series(ly[tr]).groupby(lvl[tr]).median()
        cnt = pd.Series(ly[tr]).groupby(cat_val[tr]).size()
        for j in np.where(te)[0]:
            c = cat_val[j]
            if c in m1.index and cnt[c] >= 5:
                pred[j] = m1[c]
            elif (grp[j], lvl[j]) in m2.index:
                pred[j] = m2[(grp[j], lvl[j])]
            else:
                pred[j] = m3.get(lvl[j], np.median(ly[tr]))
    # тот же расчёт, но уровень берём только по группе × ступени (ячейки крупнее, меньше шума медиан)
    pred2 = np.zeros(len(ly))
    for k in range(5):
        tr, te = fold != k, fold == k
        m2 = pd.Series(ly[tr]).groupby([grp[tr], lvl[tr]]).median()
        pred2[te] = [m2.get((g, l), np.median(ly[tr])) for g, l in zip(grp[te], lvl[te])]
    disp = pd.Series(ly).groupby(cat_val).transform(lambda v: np.abs(v - v.median()))
    return (float(np.exp(np.mean(np.abs(pred - ly)))), float(np.exp(disp.mean())),
            float(np.exp(np.mean(np.abs(pred2 - ly)))))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="папка с CSV кейса")
    ap.add_argument("--out", type=Path, default=HERE, help="куда писать review/ и submission/ (по умолчанию src/model_v)")
    a = ap.parse_args()
    run(a.data, a.out)


def run(data: Path, out_dir: Path = HERE) -> dict:
    """Весь конвейер В; возвращает промежуточные объекты (для team_run.py)."""
    a = argparse.Namespace(data=Path(data), out=Path(out_dir))
    t0 = time.time()
    np.random.seed(SEED)
    rev, sub = a.out / "review", a.out / "submission"
    rev.mkdir(parents=True, exist_ok=True)
    sub.mkdir(parents=True, exist_ok=True)

    D = build(a.data)
    keys, out, skus, val, test = D["keys"], D["out"], D["skus"], D["val"], D["test"]
    set_rate(keys, "sell", 0.5)
    print(f"[{time.time() - t0:5.0f}s] история: {len(keys)} стоящих пар; val {len(val)}, test {len(test)}")

    grid = pd.MultiIndex.from_product([out["outlet_id"], sorted(skus["sku_id"])], names=KEY).to_frame(index=False)
    FG = pair_features(keys, out, skus, grid)
    grp_of = skus.set_index("sku_id")["group"]
    FG["group_name"] = FG.index.get_level_values("sku_id").map(grp_of)
    # структурная формула на истории: μ[товар] + s[точка] + a[тип/locality/район × группа]
    fm = Formula(("type", "locality", "district")).fit(keys, out)
    fgrid = FG.index.to_frame(index=False)
    FG["formula_base"], FG["formula_s"] = fm.parts(fgrid, FG["group_name"].to_numpy())
    print(f"[{time.time() - t0:5.0f}s] признаки для {len(FG)} пар (вся сетка точка × товар)")

    F = FG.loc[pd.MultiIndex.from_frame(val[KEY])].reset_index(drop=True)
    FT = FG.loc[pd.MultiIndex.from_frame(test[KEY])].reset_index(drop=True)
    y = val["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    fold = val["outlet_id"].map(fold_of).to_numpy()
    assert np.bincount(fold).tolist() == [341, 446, 464, 374, 375]

    # --- варианты, OOF
    specs = variant_specs(F)
    rows, oofs = [], {}
    for name, (maker, cols, note) in specs.items():
        t = time.time()
        p = oof_predict(maker, cols, F, ly, fold)
        oofs[name] = p
        pr = np.expm1(p).clip(0)
        pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"], "pred": pr}).to_csv(
            rev / f"oof_{name}.csv", index=False)
        per_fold = [np.exp(np.mean(np.abs(p[fold == k] - ly[fold == k]))) for k in range(5)]
        rows.append({"вариант": name, **metrics(pr, y), "std по фолдам": float(np.std(per_fold)),
                     "сек": round(time.time() - t, 1), "что": note})
    comp = pd.DataFrame(rows).set_index("вариант")
    best = FINAL_VARIANT
    comp["финальный"] = comp.index == best
    pd.DataFrame({"outlet_id": val["outlet_id"], "sku_id": val["sku_id"],
                  "pred": np.expm1(oofs[best]).clip(0)}).to_csv(rev / "oof.csv", index=False)
    comp.to_csv(rev / "compare.csv")
    print(f"[{time.time() - t0:5.0f}s] сравнение вариантов (OOF, 5 фолдов по магазинам); финальный: {best} (минимум OOF: {comp["ошибка×"].idxmin()})")
    print(comp.drop(columns="что").round(3).to_string())

    # --- где похожесть работает: разрезы
    info = val.merge(out[["outlet_id", "seg", "locality", "is_new_outlet", "hist_months", "n_sku", "rep_id"]],
                     on="outlet_id").merge(skus[["sku_id", "name", "group", "min_pack"]], on="sku_id")
    info["новая точка"] = np.where(info["is_new_outlet"], "новая (<3 мес.)", "старая")

    def cut(col):
        t = {}
        for v, ix in info.groupby(col).groups.items():
            ix = np.asarray(ix)
            t[v] = {"n": len(ix), **{n: float(np.exp(np.mean(np.abs(oofs[n][ix] - ly[ix])))) for n in oofs}}
        return pd.DataFrame(t).T

    cuts = {c: cut(c) for c in ["group", "seg", "новая точка", "locality", "sku_id"]}
    for c, t in cuts.items():
        t["выигрыш похожести (v1/v4)"] = t["v1_rule"] / t["v4_knn"]
        t.to_csv(rev / f"cut_{c.replace(' ', '_')}.csv")
        if c != "sku_id":
            print(f"\n-- ошибка× по: {c}\n" + t.round(3).to_string())
    sk = cuts["sku_id"].join(skus.set_index("sku_id")[["name", "group"]])
    sk["kNN vs профиль"] = sk["v2_profile"] / sk["v4_knn"]
    print("\n-- товары: где kNN/MF лучше всего и хуже всего относительно профиля (v2/v4)")
    print(sk.sort_values("kNN vs профиль")[["name", "n", "v1_rule", "v2_profile", "v4_knn", "v5_stack", "kNN vs профиль"]]
          .iloc[np.r_[0:4, -4:0]].round(3).to_string())

    # --- перекос выбора: стоящие пары против новых постановок (val) по группам
    k2 = keys.merge(out[["outlet_id", "seg"]], on="outlet_id")
    stocked = k2.groupby("group")["q"].median()
    raw = np.expm1(F["rule"].to_numpy())
    sel = pd.DataFrame({"медиана q стоящих": stocked,
                        "медиана y новых (val)": info.groupby("group")["units_per_month"].median(),
                        "правило без поправки: прогноз/факт": pd.Series(raw).groupby(info["group"]).sum()
                        / info.groupby("group")["units_per_month"].sum(),
                        "медиана ln(y/правило)": pd.Series(ly - F["rule"].to_numpy()).groupby(info["group"]).median()})
    sel.to_csv(rev / "selection_bias.csv")
    print("\n-- перекос выбора по группам\n" + sel.round(3).to_string())

    # --- 3 главных промаха лучшего
    info["pred"] = np.expm1(oofs[best]).clip(0)
    info["ln_err"] = oofs[best] - ly
    info = info.join(F[["b", "nobs", "gres", "knn100", "pen", "s_dead"]])
    miss = info.reindex(info["ln_err"].abs().sort_values(ascending=False).index).head(10)
    miss.to_csv(rev / "top_misses.csv", index=False)
    print("\n-- главные промахи\n" + miss[["outlet_id", "sku_id", "name", "seg", "locality", "новая точка", "n_sku",
                                         "units_per_month", "pred", "b", "gres", "pen", "s_dead"]].round(2).to_string())

    # --- финальная модель на всех 2 000 val -> test и вся сетка
    maker, cols, _ = specs[best]
    final = maker().fit(F[cols], ly)
    ridge_m = final.ms[0] if isinstance(final, Blend) else final.v4 if isinstance(final, FormulaBlend) else final
    if hasattr(ridge_m, "steps"):
        icols = final.v4_cols if isinstance(final, FormulaBlend) else cols
        imp = pd.Series(ridge_m[-1].coef_, index=icols).sort_values(key=np.abs, ascending=False)
        if isinstance(final, FormulaBlend):
            print(f"формула в финале: вес {final.w}, β масштаба точки {final.beta}, "
                  f"сдвиг по группе {final.shift.round(3).to_dict()}")
        imp.rename("ridge_coef_std").to_csv(rev / "feature_importance.csv")
        print("\n-- важность признаков (ridge, стандартизованные коэф., топ-12)\n" + imp.head(12).round(3).to_string())
    pt = np.expm1(final.predict(FT[cols])).clip(0)
    fc = pd.DataFrame({"outlet_id": test["outlet_id"], "sku_id": test["sku_id"], "units_per_month": pt.round(3)})
    assert len(fc) == 4000 and fc["units_per_month"].notna().all() and (fc["units_per_month"] >= 0).all()
    fc.to_csv(sub / "forecast.csv", index=False)
    print(f"\n[{time.time() - t0:5.0f}s] forecast.csv: {len(fc)} пар, медиана {np.median(pt):.2f} шт./мес.")

    # --- категории: уровень ожидаемого потенциала (модель), для стоящих пар — 50/50 с их историей
    sg = pd.Series(final.predict(FG[cols]), index=FG.index)
    grid_raw = sg.copy()  # прогноз модели для всех пар — кандидаты в new / «не ставить»
    hist = keys.set_index(KEY)["y_hist"]
    hi = sg.index.intersection(hist.index)
    sg.loc[hi] = 0.5 * sg.loc[hi] + 0.5 * hist.loc[hi]
    # однородность на val при 3..6 категориях — score val-пар берём из OOF, чтобы не подглядывать
    sg_oof = sg.copy()
    sg_oof.loc[pd.MultiIndex.from_frame(val[KEY])] = oofs[best]
    hom = []
    starter_cat = (val["outlet_id"].map(out.set_index("outlet_id")["seg"]) + "").to_numpy()
    e_st, d_st, _ = category_error(np.array([f"{s}_{c}" for s, c in zip(val["sku_id"], starter_cat)]),
                                val["sku_id"].to_numpy(), info["group"].to_numpy(), ly, fold)
    hom.append({"категорий": "тип точки (стартер)", "S2-эмуляция ошибка×": e_st, "разброс внутри×": d_st})
    for n in (3, 4, 5, 6):
        cats = make_categories(sg_oof, out, n)
        cv = cats.loc[pd.MultiIndex.from_frame(val[KEY])].to_numpy()
        e, d, e2 = category_error(cv, val["sku_id"].to_numpy(), info["group"].to_numpy(), ly, fold)
        hom.append({"категорий": n, "S2-эмуляция ошибка×": e, "разброс внутри×": d, "S2 по группе×ступени": e2})
    hom = pd.DataFrame(hom)
    hom.to_csv(rev / "categories_homogeneity.csv", index=False)
    print("\n-- однородность категорий на val (меньше — лучше)\n" + hom.round(3).to_string())

    cats = make_categories(sg, out, N_CATS)
    cdf = cats.rename("category").reset_index()
    cdf.to_csv(sub / "categories.csv", index=False)
    # описание категории одной фразой: диапазон ожидаемых штук и типичный тип/locality
    dd = cdf.merge(out[["outlet_id", "type", "locality"]], on="outlet_id")
    dd["exp_units"] = np.expm1(sg.loc[pd.MultiIndex.from_frame(cdf[KEY])].to_numpy()).clip(0)
    desc = dd.groupby("category").agg(
        sku_id=("sku_id", "first"), outlets=("outlet_id", "size"),
        units_lo=("exp_units", lambda v: round(float(np.quantile(v, 0.1)), 1)),
        units_med=("exp_units", lambda v: round(float(np.median(v)), 1)),
        units_hi=("exp_units", lambda v: round(float(np.quantile(v, 0.9)), 1)),
        top_type=("type", lambda v: f"{v.value_counts().index[0]} {100 * v.value_counts(normalize=True).iloc[0]:.0f}%"),
        example=("outlet_id", "first")).reset_index()
    desc = desc.merge(skus[["sku_id", "name"]], on="sku_id")
    desc["phrase"] = [f"{r['name']}: ожидаем {r.units_lo}–{r.units_hi} шт./мес. (медиана {r.units_med}), "
                      f"чаще всего {r.top_type}" if not r.category.endswith("_KA") else
                      f"{r['name']}: сети (ключевые клиенты), своя шкала, медиана {r.units_med} шт./мес."
                      for _, r in desc.iterrows()]
    desc.to_csv(sub / "categories_desc.csv", index=False)
    nc = cdf.groupby("sku_id")["category"].nunique()
    print(f"categories.csv: {len(cdf)} строк, категорий на товар {nc.min()}–{nc.max()} (включая KA)")
    # --- план ТП: current / new / do_not_sell
    D["data"] = a.data
    build_plan(D, grid_raw, oofs[best], ly, fold, FG["rule"], FG["pen"], rev, sub)
    print(f"[{time.time() - t0:5.0f}s] готово")
    return dict(locals())


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    main()
