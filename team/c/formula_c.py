"""В · «формулы вместо ML»: структурная мультипликативная формула, hurdle для кормов, EB-сжатие.

  python team/c/formula_c.py --data data          # ~3 мин, детерминировано

1. Формула на истории (темп стоящих пар, features_c):
     ln(1+q) = μ[товар] + s[точка] + a[тип, группа] + a[locality, группа] + a[район, группа] (+ a[площадь, группа])
   Взвешенный ridge (backfitting), затем на val: сдвиг по группе + наклон β к масштабу точки (OOF).
   Абляция по членам, таблицы коэффициентов; как признак v4 и в смеси с v4 и с A+В (45/55).
2. Hurdle для кормов: P(y < 2) логистикой + объём ridge, прогноз = медиана смеси; сигнал «берёт премиум».
3. EB-сжатие: λ = σ²/τ² для μ[товар, сегмент] по сегментам и для масштаба точки (сеть / новая / прочие).

Протокол: dev = val без review/holdout_pairs.csv; 3 разбиения dev по точкам (seed 11/22/33, как
experiments_c.py). Holdout считается один раз в конце и помечается † (полуиспользован).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from experiments_c import dev_folds, gerr, oof  # noqa: E402
from features_c import build, set_rate  # noqa: E402
from models_c import FEED_ANIMAL, Formula, calib_fit, calib_oof, feed_features, pair_features  # noqa: E402
from run_c import KEY, ridge, variant_specs  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = (11, 22, 33)
W_A = 0.45  # вес А в принятой смеси А+В (codex_ab/REPORT.md)


# ---------------------------------------------------------------- 2. hurdle для кормов
class FeedHurdle:
    SMALL = 2.0

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, ly):
        y = np.expm1(ly)
        z = (y < self.SMALL).astype(int)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(X[self.cols], z)
        big = z == 0
        self.reg = ridge().fit(X.loc[big, self.cols], ly[big])
        self.e = np.sort(ly[big] - self.reg.predict(X.loc[big, self.cols]))
        self.small = np.sort(ly[~big]) if (~big).any() else np.array([0.0])
        return self

    def predict(self, X):
        p = self.clf.predict_proba(X[self.cols])[:, 1]
        mv = self.reg.predict(X[self.cols])
        out = np.empty(len(p))
        hi = p >= 0.5
        out[hi] = np.quantile(self.small, np.clip(0.5 / np.maximum(p[hi], 1e-9), 0, 1))
        qv = np.clip((0.5 - p[~hi]) / (1 - p[~hi]), 0, 1)
        out[~hi] = mv[~hi] + np.quantile(self.e, qv)
        return out


class WithFeedHurdle:
    """v4 для всех пар; для кормов — медиана смеси hurdle."""

    def __init__(self, cols_main, cols_feed):
        self.cm, self.cf = cols_main, cols_feed

    def fit(self, X, y):
        self.main = ridge().fit(X[self.cm], y)
        f = X["g_Корма"].to_numpy() == 1
        self.h = FeedHurdle(self.cf).fit(X[f].reset_index(drop=True), y[f])
        return self

    def predict(self, X):
        p = self.main.predict(X[self.cm])
        f = X["g_Корма"].to_numpy() == 1
        if f.any():
            p[f] = self.h.predict(X[f].reset_index(drop=True))
        return p


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    rev = HERE / "review"
    t0 = time.time()
    D = build(a.data)
    keys, out, skus, val = D["keys"], D["out"], D["skus"], D["val"]
    set_rate(keys, "sell", 0.5)
    o = out.set_index("outlet_id")
    # площадь: терциль внутри типа точки
    out = out.copy()
    out["area_bin"] = out.groupby("type")["log_area"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False)).astype(int)
    vi = pd.MultiIndex.from_frame(val[KEY])
    grid = pd.MultiIndex.from_product([out["outlet_id"], sorted(skus["sku_id"])], names=KEY).to_frame(index=False)
    FG = pair_features(keys, out, skus, grid).loc[vi].reset_index(drop=True)
    FE = pair_features(keys, out, skus, grid, eb=True).loc[vi].reset_index(drop=True)
    FF = feed_features(keys, out, val[KEY]).reset_index(drop=True)
    grp_all = val["sku_id"].map(skus.set_index("sku_id")["group"]).to_numpy()
    for X in (FG, FE):
        X["group_name"] = grp_all
    y = val["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    print(f"[{time.time() - t0:4.0f}s] признаки")

    hold_set = pd.MultiIndex.from_frame(pd.read_csv(rev / "holdout_pairs.csv")[KEY])
    hold = vi.isin(hold_set)
    dev = ~hold
    od = val.loc[dev, "outlet_id"].reset_index(drop=True)
    lyd, lyh, gd, gh = ly[dev], ly[hold], grp_all[dev], grp_all[hold]
    feed_d, feed_h = np.isin(val.loc[dev, "sku_id"], list(FEED_ANIMAL)), np.isin(val.loc[hold, "sku_id"], list(FEED_ANIMAL))
    folds = {sd: dev_folds(od, sd) for sd in SEEDS}

    # ---- формулы на истории: полная и абляции
    variants = {
        "формула: товар + точка": (),
        "формула: + тип×группа": ("type",),
        "формула: + тип, locality ×группа": ("type", "locality"),
        "формула: + тип, locality, район ×группа": ("type", "locality", "district"),
        "формула: + … + площадь×группа": ("type", "locality", "district", "area_bin"),
    }
    fm_store, res = {}, {}
    for name, terms in variants.items():
        fm = Formula(terms).fit(keys, out)
        fm_store[name] = fm
        base, s = fm.parts(val[KEY], grp_all)
        res[name] = (base, s)
    FULL = "формула: + тип, locality, район ×группа"

    # ---- A и смесь А+В из codex_ab (OOF с переобучением А внутри частей)
    cab = HERE / "review" / "codex_ab"
    ab = {}
    for sd in SEEDS:
        t = pd.read_csv(cab / f"oof_refit_{sd}.csv").set_index(KEY)
        t = t.reindex(pd.MultiIndex.from_frame(val.loc[dev, KEY]))
        ab[sd] = t
        assert (t["fold"].to_numpy() == folds[sd]).all(), "разбиение codex_ab не совпало с dev_folds"
    hab = pd.read_csv(cab / "holdout_refit.csv").set_index(KEY).reindex(pd.MultiIndex.from_frame(val.loc[hold, KEY]))

    # ---- модели на dev (3 разбиения)
    specs = variant_specs(FG)
    v4m, v4c = specs["v4_knn"][0], specs["v4_knn"][1]
    feed_cols = list(FF.columns)
    Xd = pd.concat([FG, FF], axis=1)[dev].reset_index(drop=True)
    Xe = pd.concat([FE, FF], axis=1)[dev].reset_index(drop=True)
    Xh = pd.concat([FG, FF], axis=1)[hold].reset_index(drop=True)
    Xeh = pd.concat([FE, FF], axis=1)[hold].reset_index(drop=True)
    fb, fs = res[FULL]
    for X, m in ((Xd, dev), (Xh, hold)):
        X["formula_base"], X["formula_s"] = fb[m], fs[m]
    rows, preds = [], {}

    def record(name, sd, p):
        fold = folds[sd]
        pf = [gerr(p[fold == k], lyd[fold == k]) for k in range(5)]
        preds[(name, sd)] = p
        rows.append({"вариант": name, "seed": sd, "ошибка×": gerr(p, lyd), "std по фолдам": np.std(pf),
                     "корма": gerr(p[feed_d], lyd[feed_d]), "без кормов": gerr(p[~feed_d], lyd[~feed_d]),
                     "S39 премиум корм": gerr(p[(val.loc[dev, "sku_id"] == "S39").to_numpy()],
                                            lyd[(val.loc[dev, "sku_id"] == "S39").to_numpy()]),
                     **{f"ф{k}": pf[k] for k in range(5)}})

    betas = {}
    for sd in SEEDS:
        fold = folds[sd]
        for name, (base, s) in res.items():
            p, bs = calib_oof(base[dev], s[dev], lyd, gd, fold)
            record(name, sd, p)
            betas[(name, sd)] = bs
        p_shift, _ = calib_oof(fb[dev], fs[dev], lyd, gd, fold, betas=np.array([1.0]))
        record("формула (полная), β = 1, только сдвиг", sd, p_shift)
        v4 = oof(v4m, v4c, Xd, lyd, fold)
        record("v4 kNN (финал)", sd, v4)
        if sd == SEEDS[0]:
            print("v4 здесь против В в codex_ab (макс. |Δln|):", float(np.max(np.abs(np.log1p(ab[sd]["c"].to_numpy()) - v4))))
        record("v4 + формула как признак", sd, oof(ridge, v4c + ["formula_base", "formula_s"], Xd, lyd, fold))
        pf_full = preds[(FULL, sd)]
        for w in (0.2, 0.3, 0.4):
            record(f"смесь v4 + {int(w * 100)}% формулы", sd, (1 - w) * v4 + w * pf_full)
        la, lc = np.log1p(ab[sd]["a"].to_numpy()), np.log1p(ab[sd]["c"].to_numpy())
        abb = W_A * la + (1 - W_A) * lc
        record("А+В 45/55 (принято Codex)", sd, abb)
        for w in (0.1, 0.2, 0.3):
            record(f"А+В + {int(w * 100)}% формулы", sd, (1 - w) * abb + w * pf_full)
        record("v4 + hurdle кормов", sd, oof(lambda: WithFeedHurdle(v4c, v4c + feed_cols), v4c + feed_cols, Xd, lyd, fold))
        record("v4 с EB-сжатием", sd, oof(v4m, v4c, Xe, lyd, fold))
        print(f"[{time.time() - t0:4.0f}s] seed {sd}")
    st = pd.DataFrame(rows)
    st.to_csv(rev / "formula_dev_by_seed.csv", index=False)

    # ---- сводка и приёмка (по dev): база — v4, для вариантов с А — А+В
    summ = st.groupby("вариант", sort=False).agg(dev=("ошибка×", "mean"), dev_std=("ошибка×", "std"),
                                                fold_std=("std по фолдам", "mean"), корма=("корма", "mean"),
                                                без_кормов=("без кормов", "mean"), S39=("S39 премиум корм", "mean"))
    for name in summ.index:
        ref = "А+В 45/55 (принято Codex)" if name.startswith("А+В +") else "v4 kNN (финал)"
        gains = [st[(st.вариант == ref) & (st.seed == sd)]["ошибка×"].iloc[0]
                 - st[(st.вариант == name) & (st.seed == sd)]["ошибка×"].iloc[0] for sd in SEEDS]
        fstd = [st[(st.вариант == name) & (st.seed == sd)]["std по фолдам"].iloc[0] for sd in SEEDS]
        summ.loc[name, "база"] = ref
        summ.loc[name, "выигрыш (ср.)"] = np.mean(gains)
        summ.loc[name, "побед из 3"] = int(sum(g > 0 for g in gains))
        summ.loc[name, "выигрыш > std во всех"] = bool(all(g > f for g, f in zip(gains, fstd)))

    # ---- holdout один раз (†): модели на всём dev
    def hold_formula(base, s):
        b, sh = calib_fit(base[dev], s[dev], lyd, gd)
        return base[hold] + b * s[hold] + pd.Series(gh).map(sh).fillna(sh.median()).to_numpy()
    hp = {}
    for name, (base, s) in res.items():
        hp[name] = hold_formula(base, s)
    hp["v4 kNN (финал)"] = v4h = v4m().fit(Xd[v4c], lyd).predict(Xh[v4c])
    hp["v4 + формула как признак"] = ridge().fit(Xd[v4c + ["formula_base", "formula_s"]], lyd).predict(
        Xh[v4c + ["formula_base", "formula_s"]])
    for w in (0.2, 0.3, 0.4):
        hp[f"смесь v4 + {int(w * 100)}% формулы"] = (1 - w) * v4h + w * hp[FULL]
    abh = W_A * np.log1p(hab["a"].to_numpy()) + (1 - W_A) * np.log1p(hab["c"].to_numpy())
    hp["А+В 45/55 (принято Codex)"] = abh
    for w in (0.1, 0.2, 0.3):
        hp[f"А+В + {int(w * 100)}% формулы"] = (1 - w) * abh + w * hp[FULL]
    hp["v4 + hurdle кормов"] = WithFeedHurdle(v4c, v4c + feed_cols).fit(Xd, lyd).predict(Xh)
    hp["v4 с EB-сжатием"] = v4m().fit(Xe[v4c], lyd).predict(Xeh[v4c])
    for name, p in hp.items():
        summ.loc[name, "holdout†"] = gerr(p, lyh)
        summ.loc[name, "holdout† корма"] = gerr(p[feed_h], lyh[feed_h])
    for name in summ.index:
        ref = summ.loc[name, "база"]
        hold_ok = summ.loc[name, "holdout†"] <= summ.loc[ref, "holdout†"] if name != ref else True
        strong = summ.loc[name, "выигрыш > std во всех"]
        stable = summ.loc[name, "побед из 3"] == 3
        summ.loc[name, "принято"] = ("база" if name == ref else
                                     "да" if (strong or stable) and hold_ok else "нет")
    summ.to_csv(rev / "formula_summary.csv")
    print("\n-- dev (3 разбиения), holdout† один раз\n" + summ.drop(columns=["база"]).round(4).to_string())

    # ---- коэффициенты формулы (на всей истории)
    fm = fm_store[FULL]
    tabs = []
    for t in fm.terms:
        e = fm.eff[t].rename("a").to_frame()
        e["уровень"], e["группа"] = zip(*[x.split("|") for x in e.index])
        e["член"], e["в разах"], e["пар"] = t, np.exp(e["a"]), fm.n[t]
        tabs.append(e)
    co = pd.concat(tabs).reset_index(drop=True)
    co = co.reindex(co["a"].abs().sort_values(ascending=False).index)
    mu = fm.mu.rename("μ").to_frame().join(skus.set_index("sku_id")[["name", "group"]])
    mu["шт/мес при s=0"] = np.expm1(mu["μ"])
    co.to_csv(rev / "formula_coefficients.csv", index=False)
    mu.sort_values("μ", ascending=False).to_csv(rev / "formula_mu_sku.csv")
    ab_beta = {k: v for k, v in betas.items() if k[0] == FULL}
    b_full, sh_full = calib_fit(fb[dev], fs[dev], lyd, gd)
    print("\n-- главные сродства (|a| по убыванию)\n" + co.head(15)[["член", "уровень", "группа", "a", "в разах", "пар"]].round(3).to_string())
    print(f"\nβ к масштабу точки (по частям): {sorted(set(sum(ab_beta.values(), [])))}; на всём dev β = {b_full}")
    print("сдвиг перекоса выбора по группе (ln):", sh_full.round(3).to_dict())
    print(f"σ остатка формулы на истории: {np.std(fm.resid):.3f}")
    # EB: какие λ получились
    from models_c import Additive
    add = Additive(lam_b=3, eb=True)
    add.outlet_groups = np.where(out["is_key_account"].to_numpy() == 1, 2, np.where(out["is_new_outlet"].to_numpy(), 1, 0))
    add.fit(keys, out)
    print("EB λ μ[товар, сегмент] по сегментам:", dict(zip(add.seg_names, np.round(add.lam_mu_eb, 1))),
          "| λ масштаба точки (прочие/новые/сети):",
          [round(float(add.lam_b_eb[add.outlet_groups == g][0]), 2) for g in (0, 1, 2)])
    pd.DataFrame({"сегмент": add.seg_names, "λ_mu_EB": add.lam_mu_eb}).to_csv(rev / "formula_eb_lambdas.csv", index=False)
    print(f"[{time.time() - t0:4.0f}s] готово")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    main()
