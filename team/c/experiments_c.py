"""В · проверка улучшений по протоколу dev / holdout + ANOVA.

  python team/c/experiments_c.py --data data        # ~10 мин, всё детерминировано

Протокол:
  A. holdout = 20% val-точек (seed 2026, по outlet_id) -> review/holdout_pairs.csv. Вся разработка и выбор
     идут только на dev (80%), 5 фолдов по точкам внутри dev. Holdout трогаем один раз в конце,
     по разу для каждого финального кандидата.
  B. Изменение принимается, только если выигрыш на dev > std ошибки× по фолдам И holdout не хуже.
Задачи: стабильность (3 seed разбиения), разрыв train/OOF, кривая обучения, корма, сжатие перед
отбором new + реалистичная симуляция S3, ANOVA. Таблицы: review/exp_*.csv, review/anova_*.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from features_c import build, set_rate  # noqa: E402
from folds import fold_of  # noqa: E402
from models_c import FEED_ANIMAL, feed_features, pair_features  # noqa: E402
from plan_c import MAX_NEW, TRIM, pools_by_group, s3_realized, starter_pred, value_stats  # noqa: E402
from run_c import Blend, KEY, Shift, hgb, make_categories, ridge, variant_specs  # noqa: E402

warnings.filterwarnings("ignore")
HOLD_SEED = 2026
FOLD_SEEDS = ("common", 11, 22, 33)


def gerr(p, ly):
    return float(np.exp(np.mean(np.abs(p - ly))))


def dev_folds(outlets: pd.Series, seed) -> np.ndarray:
    if seed == "common":
        return outlets.map(fold_of).to_numpy()
    u = np.sort(outlets.unique())
    perm = np.random.default_rng(seed).permutation(len(u))
    f = dict(zip(u[perm], np.arange(len(u)) % 5))
    return outlets.map(f).to_numpy()


def oof(maker, cols, X, ly, fold, frac=1.0, outlets=None, seed=0):
    res = np.zeros(len(ly))
    for k in range(5):
        tr = fold != k
        if frac < 1.0:
            u = np.sort(outlets[tr].unique())
            keep = set(np.random.default_rng(seed + k).choice(u, int(round(frac * len(u))), replace=False))
            tr = tr & outlets.isin(keep).to_numpy()
        res[fold == k] = maker().fit(X.loc[tr, cols], ly[tr]).predict(X.loc[fold == k, cols])
    return res


class FeedSep:
    """v5 для всех пар, а для кормов — 50/50 с отдельным ridge, обученным только на кормах."""

    def __init__(self, cols_main, cols_feed):
        self.cm, self.cf = cols_main, cols_feed

    def fit(self, X, y):
        self.main = Blend([ridge, hgb], [0.5, 0.5]).fit(X[self.cm], y)
        f = X["g_Корма"].to_numpy() == 1
        self.feed = ridge().fit(X.loc[f, self.cf], y[f])
        return self

    def predict(self, X):
        p = self.main.predict(X[self.cm])
        f = X["g_Корма"].to_numpy() == 1
        p[f] = 0.5 * p[f] + 0.5 * self.feed.predict(X.loc[f, self.cf])
        return p


def specs_all(F: pd.DataFrame, feed_cols: list) -> dict:
    base = {k: (m, c) for k, (m, c, _) in variant_specs(F.drop(columns=feed_cols)).items()}
    v4c, v5c = base["v4_knn"][1], base["v5_stack"][1]
    return {
        "v1_rule": base["v1_rule"],
        "v4_knn": base["v4_knn"],
        "v5_stack": base["v5_stack"],
        "v4_knn+корма": (ridge, v4c + feed_cols),
        "v5_stack+корма": (lambda: Blend([ridge, hgb], [0.5, 0.5]), v5c + feed_cols),
        "v5+отдельно корма": (lambda: FeedSep(v5c, v4c + feed_cols), v5c + feed_cols),
    }


# ---------------------------------------------------------------- отбор new: правила и симуляция
def pick_rules(v: pd.DataFrame) -> dict:
    ka = v["ka"] == 1
    return {
        "EV > 0 (текущее)": (v["ev"] > 0, v["ev"], None),
        "EV сжатый > 0": (v["ev_s"] > 0, v["ev_s"], None),
        "EV > 0 и риск ≤ 30%": ((v["ev"] > 0) & (v["pf"] <= 0.3), v["ev"], None),
        "EV > 0, ранг по 25%-квантилю": (v["ev"] > 0, v["q25v"], None),
        "EV > 0, KA ≤ 5 на ТП": (v["ev"] > 0, v["ev"], ka),
        "медиана: 2·прогноз ≥ партии": (2 * v["med"] >= v["pack"], v["med"] * v["uprice"], None),
        "стартер: 2·прогноз ≥ партии": (2 * v["starter"] >= v["pack"], v["starter"] * v["uprice"], None),
    }


def simulate(v: pd.DataFrame, mode: str, frac: float = 0.1) -> pd.DataFrame:
    """mode=rep: топ-15 на ТП среди его пар; mode=pool: глобальный топ-frac всех пар (имитация отбора
    из тысяч кандидатов: берём только «верх верха»)."""
    s3, ok = s3_realized(v["y"].to_numpy(), v["pack"].to_numpy(), v["uprice"].to_numpy())
    v = v.assign(s3=s3, ok=ok)
    rows = []
    for name, (mask, score, ka) in pick_rules(v).items():
        d = v[mask].assign(score=score[mask]).sort_values("score", ascending=False)
        if mode == "rep":
            if ka is not None:
                d = pd.concat([d[d["ka"] == 1].groupby("rep_id").head(5), d[d["ka"] == 0]]).sort_values(
                    "score", ascending=False)
            d = d.groupby("rep_id").head(MAX_NEW)
        else:
            n = int(round(frac * len(v)))
            if ka is not None:
                d = pd.concat([d[d["ka"] == 1].head(max(1, n // 10)), d[d["ka"] == 0]]).sort_values(
                    "score", ascending=False)
            d = d.head(n)
        rows.append({"правило": name, "режим": mode if mode == "rep" else f"pool top {int(frac * 100)}%",
                     "постановок": len(d), "провалов": int((~d["ok"]).sum()),
                     "S3, тыс ₸": d["s3"].sum() / 1e3, "штраф, тыс ₸": d.loc[~d["ok"], "s3"].sum() / 1e3,
                     "E[y]/факт (сумма)": d["ey"].sum() / max(d["y"].sum(), 1e-9),
                     "E[y]/факт (медиана)": float(np.median(d["ey"] / d["y"].clip(lower=0.5))) if len(d) else np.nan,
                     "доля KA": float(d["ka"].mean()) if len(d) else 0.0})
    return pd.DataFrame(rows)


def shrink_alpha(m, anchor, ly, grp) -> dict:
    """α по группе: наклон регрессии (ly − якорь) на (m − якорь) без свободного члена; 0..1."""
    a = {}
    for g in np.unique(grp):
        x, yv = (m - anchor)[grp == g], (ly - anchor)[grp == g]
        a[g] = float(np.clip((x * yv).sum() / max((x * x).sum(), 1e-9), 0, 1))
    return a


def value_frame(v, m, anchor_m, alpha, pools, pools_s):
    g = v["group"].to_numpy()
    pack, up = v["pack"].to_numpy(), v["uprice"].to_numpy()
    ey, pf, ev = value_stats(m, g, pack, up, pools)
    ms = anchor_m + np.array([alpha[x] for x in g]) * (m - anchor_m)
    _, pfs, evs = value_stats(ms, g, pack, up, pools_s)
    e25 = np.array([np.quantile(pools.get(x, pools["_all"]), 0.25) for x in g])
    return v.assign(med=np.expm1(m).clip(0), ey=ey, pf=pf, ev=ev, ev_s=evs, pf_s=pfs,
                    q25v=np.expm1(m + e25).clip(0) * up)


# ---------------------------------------------------------------- ANOVA
def ols_rss(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), np.linalg.matrix_rank(X)


def two_way(df: pd.DataFrame, a: str, b: str, yc: str) -> pd.DataFrame:
    y = df[yc].to_numpy(float)
    A = pd.get_dummies(df[a], drop_first=True, dtype=float).to_numpy()
    B = pd.get_dummies(df[b], drop_first=True, dtype=float).to_numpy()
    AB = np.hstack([A[:, [i]] * B[:, [j]] for i in range(A.shape[1]) for j in range(B.shape[1])])
    one = np.ones((len(y), 1))
    rss_a, _ = ols_rss(np.hstack([one, A]), y)
    rss_b, _ = ols_rss(np.hstack([one, B]), y)
    rss_ab, r_ab = ols_rss(np.hstack([one, A, B]), y)
    rss_full, r_full = ols_rss(np.hstack([one, A, B, AB]), y)
    df_res = len(y) - r_full
    ms_res = rss_full / df_res
    sst = float(((y - y.mean()) ** 2).sum())
    rows = []
    for name, ss, d in [(a, rss_b - rss_ab, A.shape[1]), (b, rss_a - rss_ab, B.shape[1]),
                        (f"{a} × {b}", rss_ab - rss_full, r_full - r_ab)]:
        Fv = (ss / d) / ms_res
        rows.append({"фактор": name, "SS (тип II)": ss, "df": d, "F": Fv, "p": stats.f.sf(Fv, d, df_res),
                     "частичная η²": ss / (ss + rss_full), "η² от общей": ss / sst})
    rows.append({"фактор": "остаток", "SS (тип II)": rss_full, "df": df_res, "F": np.nan, "p": np.nan,
                 "частичная η²": np.nan, "η² от общей": rss_full / sst})
    return pd.DataFrame(rows)


def one_way_by_sku(ly, sku, cat, grp) -> pd.DataFrame:
    rows = []
    for s in np.unique(sku):
        m = sku == s
        y, c = ly[m], cat[m]
        groups = [y[c == u] for u in np.unique(c) if (c == u).sum() >= 2]
        k = len(groups)
        if k < 2:
            continue
        n = sum(len(x) for x in groups)
        yy = np.concatenate(groups)
        ssb = sum(len(x) * (x.mean() - yy.mean()) ** 2 for x in groups)
        sst = ((yy - yy.mean()) ** 2).sum()
        msw = (sst - ssb) / (n - k)
        Fv, p = stats.f_oneway(*groups)
        H, pk = stats.kruskal(*groups)
        rows.append({"sku_id": s, "group": grp[m][0], "n": n, "категорий": k, "η²": ssb / sst,
                     "ω²": max(0.0, (ssb - (k - 1) * msw) / (sst + msw)), "F": Fv, "p_ANOVA": p,
                     "H": H, "p_KW": pk})
    return pd.DataFrame(rows)


def run_anova(D, F, val, ly, rev):
    keys, out = D["keys"], D["out"]
    o = out.set_index("outlet_id")
    vi = pd.MultiIndex.from_frame(val[KEY])
    # (a) категории: score val-пар — OOF лучшей модели (полный val, общие фолды), шкала — вся сетка
    oof_full = pd.read_csv(rev / "oof.csv").set_index(KEY)["pred"].reindex(vi)
    # ступень val-пары: ближайшая (в ln) медиана ступени этого товара из categories_desc — по OOF-прогнозу
    desc = pd.read_csv(HERE / "submission" / "categories_desc.csv").set_index("category")
    cat_oof = []
    for (o_id, s), pr in zip(val[KEY].itertuples(index=False), oof_full.to_numpy()):
        if o.loc[o_id, "is_key_account"] == 1:
            cat_oof.append(f"{s}_KA")
            continue
        meds = desc[(desc["sku_id"] == s) & ~desc.index.str.endswith("_KA")]["units_med"]
        cat_oof.append(meds.index[np.argmin(np.abs(np.log1p(meds.to_numpy()) - np.log1p(pr)))])
    cat_oof = np.array(cat_oof)
    starter_cat = (val["sku_id"] + "_" + val["outlet_id"].map(o["seg"])).to_numpy()
    sku_arr, grp_arr = val["sku_id"].to_numpy(), F["group_name"].to_numpy()
    ow_ours = one_way_by_sku(ly, sku_arr, cat_oof, grp_arr).assign(категории="наши (6 ступеней + KA)")
    ow_st = one_way_by_sku(ly, sku_arr, starter_cat, grp_arr).assign(категории="тип точки (стартер)")
    ow = pd.concat([ow_ours, ow_st], ignore_index=True)
    ow.to_csv(rev / "anova_categories_by_sku.csv", index=False)
    ows = ow.groupby(["категории", "group"]).agg(η2_медиана=("η²", "median"), ω2_медиана=("ω²", "median"),
                                                 доля_p_KW_lt_005=("p_KW", lambda p: (p < 0.05).mean()))
    ows_all = ow.groupby("категории").agg(η2_медиана=("η²", "median"), η2_q25=("η²", lambda x: x.quantile(.25)),
                                          η2_q75=("η²", lambda x: x.quantile(.75)), ω2_медиана=("ω²", "median"),
                                          доля_p_KW_lt_005=("p_KW", lambda p: (p < 0.05).mean()))
    pd.concat([ows_all.assign(group="все"), ows.reset_index("group")]).to_csv(rev / "anova_categories_summary.csv")
    print("\n-- ANOVA категорий по товарам\n" + ows_all.round(3).to_string() + "\n" + ows.round(3).to_string())
    # (b) тип × группа
    vv = pd.DataFrame({"type": val["outlet_id"].map(o["type"]).to_numpy(), "group": grp_arr, "ly": ly})
    hh = keys.merge(out[["outlet_id", "type"]], on="outlet_id")[["type", "group", "y_hist"]]
    tw = pd.concat([two_way(vv, "type", "group", "ly").assign(данные="val: ответы новых постановок (2000)"),
                    two_way(hh, "type", "group", "y_hist").assign(данные=f"история: стоящие пары ({len(hh)})")])
    tw.to_csv(rev / "anova_type_x_group.csv", index=False)
    print("\n-- двухфакторная ANOVA тип × группа\n" + tw.round(4).to_string())
    # (c) перекос выбора: ответ новой постановки против темпа стоящих пар той же ячейки
    seg = out.set_index("outlet_id")[["seg", "locality"]]
    kk = keys.join(seg, on="outlet_id")
    cell = kk.groupby(["sku_id", "seg", "locality"])["y_hist"].agg(["mean", "size"])
    vc = val.join(seg, on="outlet_id").assign(ly=ly, group=grp_arr)
    vc = vc.join(cell, on=["sku_id", "seg", "locality"])
    vc = vc[vc["size"] >= 5]
    vc["d"] = vc["ly"] - vc["mean"]
    rows = []
    for g, d in list(vc.groupby("group")) + [("все", vc)]:
        t, p = stats.ttest_1samp(d["d"], 0)
        w, pw = stats.wilcoxon(d["d"])
        st_vals = kk.merge(d[["sku_id", "seg", "locality"]].drop_duplicates(), on=["sku_id", "seg", "locality"])["y_hist"]
        tw_, pw_ = stats.ttest_ind(d["ly"], st_vals, equal_var=False)
        rows.append({"group": g, "n новых": len(d), "средняя разница ln (новая − стоящие той же ячейки)": d["d"].mean(),
                     "в разах": float(np.exp(d["d"].mean())), "t (парный к ячейке)": t, "p": p, "p Wilcoxon": pw,
                     "Welch t (новые vs стоящие тех же ячеек)": tw_, "p Welch": pw_, "n стоящих": len(st_vals)})
    sb = pd.DataFrame(rows)
    sb.to_csv(rev / "anova_selection_bias.csv", index=False)
    print("\n-- перекос выбора: t-тесты\n" + sb.round(4).to_string())


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--only-anova", action="store_true", help="только ANOVA (holdout не трогается)")
    a = ap.parse_args()
    rev = HERE / "review"
    rev.mkdir(exist_ok=True)
    t0 = time.time()
    D = build(a.data)
    keys, out, skus, val = D["keys"], D["out"], D["skus"], D["val"]
    set_rate(keys, "sell", 0.5)
    vi = pd.MultiIndex.from_frame(val[KEY])
    grid = pd.MultiIndex.from_product([out["outlet_id"], sorted(skus["sku_id"])], names=KEY).to_frame(index=False)
    FG = pair_features(keys, out, skus, grid).loc[vi]
    FF = feed_features(keys, out, val[KEY])
    feed_cols = list(FF.columns)
    F = pd.concat([FG, FF], axis=1).loc[vi].reset_index(drop=True)
    F["group_name"] = val["sku_id"].map(skus.set_index("sku_id")["group"]).to_numpy()
    y = val["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    is_feed = val["sku_id"].isin(FEED_ANIMAL).to_numpy()
    print(f"[{time.time() - t0:4.0f}s] признаки готовы")
    if a.only_anova:
        run_anova(D, F, val, ly, HERE / "review")
        return

    # ---- A. holdout
    u = np.sort(val["outlet_id"].unique())
    hold_out = set(np.random.default_rng(HOLD_SEED).choice(u, int(round(0.2 * len(u))), replace=False))
    hold = val["outlet_id"].isin(hold_out).to_numpy()
    val.loc[hold, KEY].to_csv(rev / "holdout_pairs.csv", index=False)
    dev = ~hold
    Fd, lyd, od = F[dev].reset_index(drop=True), ly[dev], val.loc[dev, "outlet_id"].reset_index(drop=True)
    Fh, lyh = F[hold].reset_index(drop=True), ly[hold]
    fd_feed, fh_feed = is_feed[dev], is_feed[hold]
    print(f"holdout: {hold.sum()} пар, {len(hold_out)} точек; dev: {dev.sum()} пар")

    specs = specs_all(F, feed_cols)
    # ---- 6. стабильность: 4 разбиения dev
    oofs, rows = {}, []
    for seed in FOLD_SEEDS:
        fold = dev_folds(od, seed)
        for name, (mk, cols) in specs.items():
            p = oof(mk, cols, Fd, lyd, fold)
            oofs[(name, seed)] = p
            pf = [gerr(p[fold == k], lyd[fold == k]) for k in range(5)]
            rows.append({"вариант": name, "seed": str(seed), "ошибка×": gerr(p, lyd), "std по фолдам": np.std(pf),
                         "корма ошибка×": gerr(p[fd_feed], lyd[fd_feed]), "без кормов": gerr(p[~fd_feed], lyd[~fd_feed]),
                         **{f"ф{k}": pf[k] for k in range(5)}})
        print(f"[{time.time() - t0:4.0f}s] seed {seed} готов")
    st = pd.DataFrame(rows)
    st["ранг"] = st.groupby("seed")["ошибка×"].rank().astype(int)
    st.to_csv(rev / "exp_stability.csv", index=False)
    summ = st.groupby("вариант", sort=False).agg(
        dev_mean=("ошибка×", "mean"), dev_std_seeds=("ошибка×", "std"), fold_std=("std по фолдам", "mean"),
        feeds=("корма ошибка×", "mean"), no_feeds=("без кормов", "mean"),
        ranks=("ранг", lambda r: "/".join(map(str, r))))
    # парная разница по фолдам (общий seed) относительно v4
    fold_c = dev_folds(od, "common")
    for name in specs:
        dd = [np.mean(np.abs(oofs[(name, "common")] - lyd)[fold_c == k]) - np.mean(np.abs(oofs[("v4_knn", "common")]
              - lyd)[fold_c == k]) for k in range(5)]
        summ.loc[name, "Δln к v4: среднее"] = np.mean(dd)
        summ.loc[name, "Δln к v4: std"] = np.std(dd)

    # ---- train vs OOF для v5 и кривая обучения
    gap = []
    for name in ("v4_knn", "v5_stack"):
        mk, cols = specs[name]
        tr_err = gerr(mk().fit(Fd[cols], lyd).predict(Fd[cols]), lyd)
        gap.append({"вариант": name, "train ошибка×": tr_err, "OOF ошибка×": gerr(oofs[(name, "common")], lyd)})
        for frac in (0.5, 0.75):
            p = oof(mk, cols, Fd, lyd, fold_c, frac=frac, outlets=od, seed=7)
            gap.append({"вариант": name, "доля dev": frac, "OOF ошибка×": gerr(p, lyd)})
        gap.append({"вариант": name, "доля dev": 1.0, "OOF ошибка×": gerr(oofs[(name, "common")], lyd)})
    gap = pd.DataFrame(gap)
    gap.to_csv(rev / "exp_overfit_learning_curve.csv", index=False)
    print(f"[{time.time() - t0:4.0f}s] кривая обучения готова\n" + gap.round(3).to_string())

    # ---- holdout: по одному разу для каждого кандидата
    hpred = {}
    for name, (mk, cols) in specs.items():
        hpred[name] = mk().fit(Fd[cols], lyd).predict(Fh[cols])
        summ.loc[name, "holdout"] = gerr(hpred[name], lyh)
        summ.loc[name, "holdout корма"] = gerr(hpred[name][fh_feed], lyh[fh_feed])
    # правило приёмки: сравнение с более простым соседом
    pairs = [("v4_knn", "v1_rule"), ("v5_stack", "v4_knn"), ("v4_knn+корма", "v4_knn"),
             ("v5_stack+корма", "v5_stack"), ("v5+отдельно корма", "v5_stack")]
    acc = []
    for new, old in pairs:
        gain = summ.loc[old, "dev_mean"] - summ.loc[new, "dev_mean"]
        fstd = summ.loc[new, "fold_std"]
        hold_ok = summ.loc[new, "holdout"] <= summ.loc[old, "holdout"]
        acc.append({"изменение": f"{old} → {new}", "выигрыш dev": gain, "std по фолдам": fstd,
                    "holdout было": summ.loc[old, "holdout"], "holdout стало": summ.loc[new, "holdout"],
                    "принято": bool(gain > fstd and hold_ok)})
    acc = pd.DataFrame(acc)
    summ.to_csv(rev / "exp_summary.csv")
    acc.to_csv(rev / "exp_acceptance.csv", index=False)
    print("\n-- dev (4 разбиения) и holdout\n" + summ.round(4).to_string())
    print("\n-- приёмка\n" + acc.round(4).to_string())

    # ---- 1. отбор new: сжатие и реалистичная симуляция S3 (для v4 и v5)
    sk = skus.set_index("sku_id")
    o = out.set_index("outlet_id")
    disc_out = D["sales"].assign(pr=D["sales"]["price_ratio"].clip(0.85, 1.0)).groupby("outlet_id")["pr"].median()
    base = val.assign(y=y, group=F["group_name"].to_numpy(), rep_id=val["outlet_id"].map(o["rep_id"]),
                      ka=val["outlet_id"].map(o["is_key_account"]).to_numpy(),
                      pack=val["sku_id"].map(sk["min_pack"]).astype(float),
                      uprice=val["sku_id"].map(sk["price_kzt"]) * val["outlet_id"].map(disc_out).fillna(0.965))
    base["starter"] = starter_pred(D["ship"], out, val)
    bd, bh = base[dev].reset_index(drop=True), base[hold].reset_index(drop=True)
    gd, gh = bd["group"].to_numpy(), bh["group"].to_numpy()
    sims, alphas = [], []
    anchor_d, anchor_h = oofs[("v1_rule", "common")], hpred["v1_rule"]
    for name in ("v4_knn", "v5_stack"):
        m_d, m_h = oofs[(name, "common")], hpred[name]
        # dev: всё вне фолда (α, остатки) — для части k из остальных частей
        parts = []
        for k in range(5):
            te, tr = fold_c == k, fold_c != k
            al = shrink_alpha(m_d[tr], anchor_d[tr], lyd[tr], gd[tr])
            ms_tr = anchor_d[tr] + np.array([al[x] for x in gd[tr]]) * (m_d[tr] - anchor_d[tr])
            pools = pools_by_group(lyd[tr] - m_d[tr], gd[tr], TRIM)
            pools_s = pools_by_group(lyd[tr] - ms_tr, gd[tr], TRIM)
            parts.append(value_frame(bd[te], m_d[te], anchor_d[te], al, pools, pools_s))
        vd = pd.concat(parts).sort_index()
        al = shrink_alpha(m_d, anchor_d, lyd, gd)
        alphas.append({"вариант": name, **al})
        ms_all = anchor_d + np.array([al[x] for x in gd]) * (m_d - anchor_d)
        vh = value_frame(bh, m_h, anchor_h, al, pools_by_group(lyd - m_d, gd, TRIM),
                         pools_by_group(lyd - ms_all, gd, TRIM))
        for nm, vv in (("dev", vd), ("holdout", vh)):
            for mode, frac in (("rep", None), ("pool", 0.10), ("pool", 0.05)):
                s = simulate(vv, mode, frac or 0.1).assign(модель=name, выборка=nm)
                sims.append(s)
    sims = pd.concat(sims, ignore_index=True)
    sims.to_csv(rev / "exp_s3_selection.csv", index=False)
    pd.DataFrame(alphas).to_csv(rev / "exp_shrink_alpha.csv", index=False)
    print("\n-- α сжатия к правилу (по группе, на dev)\n" + pd.DataFrame(alphas).round(3).to_string())
    show = sims[sims["модель"] == "v5_stack"].pivot_table(index="правило", columns=["выборка", "режим"],
                                                          values="S3, тыс ₸", sort=False)
    print("\n-- S3, тыс ₸ (v5)\n" + show.round(0).to_string())
    show2 = sims[sims["модель"] == "v5_stack"].pivot_table(index="правило", columns=["выборка", "режим"],
                                                           values="E[y]/факт (сумма)", sort=False)
    print("\n-- «верх верха»: E[y]/факт среди отобранных (v5)\n" + show2.round(2).to_string())

    run_anova(D, F, val, ly, rev)
    print(f"[{time.time() - t0:4.0f}s] готово")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    main()
