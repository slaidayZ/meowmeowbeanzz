"""Team A — capacity × share forecast of new placements, batch risk and rep plan.

  python src/model_a/solution.py --data data

One data path, CPU only, seed 42. Writes (all under src/model_a/):
  review/oof.csv               outlet_id,sku_id,fold,units_per_month  (selected model, OOF, not rounded)
  review/oof_pred_<model>.csv  outlet_id,sku_id,pred  (format of src/common/evaluate.py)
  review/*.csv, review/report.md, review/run_info.json
  submission/forecast.csv, categories.csv, plan.csv, pair_risk.csv, capacity.csv

Features: history capacity × SKU share, outlet strength, size, and an outlet × SKU factorisation
(factorization.py). Leakage rules: history features never read val answers; every answer-based fit for fold k
(model weights, hyper-parameters, blend weight, risk model, intervals) uses the other four folds
only, with hyper-parameters tuned by an inner CV over those four folds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src" / "common"))
import features as fe  # noqa: E402
from base_clean import HIST_END  # noqa: E402
from factorization import HistoryMF, choose_mf  # noqa: E402
from folds import fold_of as common_fold_of  # noqa: E402
from learners import GBM, Design, LADRidge, Logistic  # noqa: E402

SEED = 42
N_FOLDS = 5
RISK_DNS = 0.5  # trained P(2 months < min_pack) at or above this -> do_not_sell for a test pair
LAD_ALPHAS = [1.0, 3.0, 10.0, 30.0]
GBM_STOPS = [150, 300, 500]
BLEND_WEIGHTS = np.round(np.linspace(0, 1, 11), 2)
RISK_ALPHA = 10.0
MAX_NEW_PER_REP = 15
STR = {"outlet_id": str, "sku_id": str}


def fold_of(outlet_id: str) -> int:
    return int(hashlib.sha256(outlet_id.encode("utf-8")).hexdigest()[:8], 16) % 5


def metric_row(pred, y) -> dict:
    pred = np.clip(np.asarray(pred, float), 0, None)
    y = np.asarray(y, float)
    m = y > 0
    lae = np.abs(np.log1p(pred) - np.log1p(y))
    return {"n": int(len(y)), "MAE_log1p": float(lae.mean()), "ошибка×": float(np.exp(lae.mean())),
            "WAPE,%": float(100 * np.abs(pred - y).sum() / max(y.sum(), 1e-9)),
            "в±30%,%": float(100 * (np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()) if m.any() else np.nan,
            "прогноз/факт": float(pred.sum() / max(y.sum(), 1e-9)),
            "медиана_log(прогноз/факт)": float(np.median(np.log1p(pred) - np.log1p(y)))}


def mae_log(pred_log, ly) -> float:
    return float(np.mean(np.abs(np.clip(pred_log, 0, None) - ly)))


# --------------------------------------------------------------------------- models
class CapacityShareLAD:
    """Model 1: log-linear capacity × share (median regression, ridge)."""
    name = "capacity_share"

    def __init__(self, cols, alpha):
        self.cols, self.alpha = cols, alpha

    def fit(self, d, ly):
        self.D = Design(self.cols, fe.CATEGORICAL).fit(d)
        self.m = LADRidge(self.alpha).fit(self.D.transform(d), ly)
        return self

    def predict_log(self, d):
        return self.m.predict(self.D.transform(d))


class HurdleGBM:
    """Model 2: P(repeat order, y>0) × volume when ordered (L1 boosting on log1p y).
    The point forecast is the median of the mixture (optimal for the |log1p| metric):
    0 if P(y>0) < 0.5, otherwise the (0.5-(1-p))/p quantile of the positive part."""
    name = "hurdle_gbm"

    def __init__(self, cols, n_trees):
        self.cols, self.n_trees = cols, n_trees

    def fit(self, d, ly):
        self.D = Design(self.cols, fe.CATEGORICAL).fit(d)
        x = self.D.transform(d)
        pos = ly > 0
        self.p_model = Logistic(10.0).fit(x, pos.astype(float))
        self.gbm = GBM(n_trees=max(GBM_STOPS), lr=0.05, depth=3, min_leaf=20, seed=SEED).fit(x[pos, 1:], ly[pos])
        res = ly[pos] - self.gbm.predict(x[pos, 1:], self.n_trees)
        self.res_q = np.quantile(res, np.linspace(0, 1, 101))
        return self

    def p_positive(self, d):
        return self.p_model.predict_proba(self.D.transform(d))

    def predict_log(self, d, n_trees=None):
        x = self.D.transform(d)
        med = self.gbm.predict(x[:, 1:], n_trees or self.n_trees)
        p = self.p_model.predict_proba(x)
        q = np.clip((0.5 - (1 - p)) / np.maximum(p, 1e-9), 0, 1)
        shift = np.interp(q, np.linspace(0, 1, 101), self.res_q) - np.interp(0.5, np.linspace(0, 1, 101), self.res_q)
        return np.where(p < 0.5, 0.0, med + shift)


def inner_tune(d: pd.DataFrame, ly: np.ndarray, folds: np.ndarray, cols: list[str]) -> dict:
    """Choose LAD alpha, GBM trees and blend weight by CV over the given (training) folds only."""
    lad_oof = {a: np.zeros(len(ly)) for a in LAD_ALPHAS}
    gbm_oof = {t: np.zeros(len(ly)) for t in GBM_STOPS}
    for k in np.unique(folds):
        tr, ho = folds != k, folds == k
        for a in LAD_ALPHAS:
            lad_oof[a][ho] = CapacityShareLAD(cols, a).fit(d[tr], ly[tr]).predict_log(d[ho])
        h = HurdleGBM(cols, max(GBM_STOPS)).fit(d[tr], ly[tr])
        for t in GBM_STOPS:
            gbm_oof[t][ho] = h.predict_log(d[ho], t)
    alpha = min(LAD_ALPHAS, key=lambda a: mae_log(lad_oof[a], ly))
    trees = min(GBM_STOPS, key=lambda t: mae_log(gbm_oof[t], ly))
    w = min(BLEND_WEIGHTS, key=lambda w: mae_log(w * lad_oof[alpha] + (1 - w) * gbm_oof[trees], ly))
    resid = (w * lad_oof[alpha] + (1 - w) * gbm_oof[trees]) - ly
    return {"alpha": alpha, "trees": trees, "w_capacity_share": float(w), "inner_resid": resid,
            "inner_blend_log": w * lad_oof[alpha] + (1 - w) * gbm_oof[trees]}


def fit_family(d, ly, folds, cols):
    """Tune inside the training folds, then fit both models on all training rows."""
    p = inner_tune(d, ly, folds, cols)
    m1 = CapacityShareLAD(cols, p["alpha"]).fit(d, ly)
    m2 = HurdleGBM(cols, p["trees"]).fit(d, ly)
    return p, m1, m2


def predict_family(p, m1, m2, q):
    l1, l2 = m1.predict_log(q), m2.predict_log(q)
    lb = p["w_capacity_share"] * l1 + (1 - p["w_capacity_share"]) * l2
    return {"capacity_share": l1, "hurdle_gbm": l2, "blend": lb}, m2.p_positive(q)


RISK_COLS = fe.ALL_FEATURES + ["l_m1_vs_pack", "l_idx_vs_pack"]


def fit_risk(d, y):
    """Trained probability that two months of shipments stay below min_pack."""
    D = Design(RISK_COLS, fe.CATEGORICAL).fit(d)
    fail = (2 * y < d["min_pack"].to_numpy(float)).astype(float)
    return D, Logistic(RISK_ALPHA).fit(D.transform(d), fail)


def lognormal_risk(pred_log, min_pack, sigma):
    """Approximation from the point forecast: P(2y < min_pack) with log1p residual ~ N(0, sigma)."""
    from math import erf, sqrt
    z = (np.log1p(min_pack / 2.0) - pred_log) / sigma
    return 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))


# --------------------------------------------------------------------------- starter
def starter_clean(F: dict, pairs: pd.DataFrame) -> np.ndarray:
    """Starter logic (src/common/starter_clean.py) on cleaned units — reproduced, no val answers."""
    ship = F["ship"]
    ship = ship[~ship["is_dup"]]
    sales = ship[(ship["doc_type"] == "отгрузка") & (ship["units"] > 0)]
    g = sales.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({"first": g["date"].min(), "n_ship": g.size()})
    st["units"] = ship.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st.index).clip(lower=0)
    first = pd.to_datetime(st["first"])
    months = (HIST_END.year - first.dt.year) * 12 + (HIST_END.month - first.dt.month) + 1
    st["q"] = st["units"] / months.clip(lower=1)
    stocked = st[st["n_ship"] >= 2].reset_index()
    o = F["outlets"]
    cat = dict(zip(o["outlet_id"], np.where(o["is_key_account"] == 1, "KA", o["type"])))
    stocked["category"] = stocked["outlet_id"].map(cat)
    rate = stocked.groupby(["sku_id", "category"])["q"].median().rename("rate").reset_index()
    sku_med = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()
    f = pairs[["outlet_id", "sku_id"]].copy()
    f["category"] = f["outlet_id"].map(cat)
    f = f.merge(rate, on=["sku_id", "category"], how="left").merge(sku_med, on="sku_id", how="left")
    return f["rate"].fillna(f["sku_median"]).fillna(0).to_numpy(float)


# --------------------------------------------------------------------------- no movement
STALL_SINGLE_DAYS = 60    # one shipment and no repeat for 60+ days (outlets reorder every 1–3 weeks)
# A second rule "ordered before, nothing for 120+ days while the outlet buys other SKUs" was tested with the
# same backtest: only 45% of flagged pairs failed to sell min_pack (54% reordered) -> dropped.
BACKTEST_SHIFT_DAYS = 91
BACKTEST_HORIZON_DAYS = 61


def _stall_flags(sales: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    s = sales[sales["d"] <= cutoff]
    g = s.groupby(["outlet_id", "sku_id"]).agg(n=("d", "nunique"), first=("d", "min"), last=("d", "max")).reset_index()
    o_last = s.groupby("outlet_id")["d"].max().rename("outlet_last")
    g = g.join(o_last, on="outlet_id")
    since_first = (cutoff - g["first"]).dt.days
    single = (g["n"] == 1) & (since_first >= STALL_SINGLE_DAYS)
    g["rule"] = np.where(single, "одна отгрузка, 60+ дн. без повтора", "")
    g["stall_reason"] = np.where(
        single, "без движения: одна отгрузка " + g["first"].dt.strftime("%Y-%m-%d") + ", повторного заказа "
        + since_first.astype(str) + " дн. нет", "")
    return g[g["rule"] != ""][["outlet_id", "sku_id", "rule", "stall_reason"]]


def no_movement(F: dict, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stocked SKU without movement + a backtest of the same rule 3 months earlier on history only:
    did the flagged pairs ship at least one min_pack in the next 2 months?"""
    sales = F["ship"][F["ship"]["is_sale"]][["outlet_id", "sku_id", "date", "units"]].copy()
    sales["d"] = pd.to_datetime(sales["date"])
    flags = _stall_flags(sales, end)
    cut = end - pd.Timedelta(days=BACKTEST_SHIFT_DAYS)
    bt = _stall_flags(sales, cut)
    after = sales[(sales["d"] > cut) & (sales["d"] <= cut + pd.Timedelta(days=BACKTEST_HORIZON_DAYS))]
    fut = after.groupby(["outlet_id", "sku_id"])["units"].sum().rename("units_next_2m")
    pack = F["skus"].set_index("sku_id")["min_pack"]
    stocked = sales[sales["d"] <= cut][["outlet_id", "sku_id"]].drop_duplicates()
    stocked = stocked.join(fut, on=["outlet_id", "sku_id"]).fillna({"units_next_2m": 0})
    stocked["no_pack"] = stocked["units_next_2m"] < stocked["sku_id"].map(pack)
    bt = bt.merge(stocked, on=["outlet_id", "sku_id"])
    rows = [{"правило": r, "пар отмечено": int(len(g)), "не продали min_pack за 2 мес., %": float(100 * g["no_pack"].mean()),
             "снова заказали за 2 мес., %": float(100 * (g["units_next_2m"] > 0).mean())} for r, g in bt.groupby("rule")]
    rows.append({"правило": "все продаваемые пары (база)", "пар отмечено": int(len(stocked)),
                 "не продали min_pack за 2 мес., %": float(100 * stocked["no_pack"].mean()),
                 "снова заказали за 2 мес., %": float(100 * (stocked["units_next_2m"] > 0).mean())})
    return flags[["outlet_id", "sku_id", "stall_reason"]], pd.DataFrame(rows)


# --------------------------------------------------------------------------- reports
SEGMENTS = [("format", "формат (сеть отдельно)"), ("type", "тип точки"), ("group", "товарная группа"),
            ("new_outlet", "новая точка"), ("locality", "местность"), ("big_batch", "крупные партии")]


def segment_table(v: pd.DataFrame, models: dict) -> pd.DataFrame:
    rows = []
    for name, pred in models.items():
        for col, title in SEGMENTS:
            for key, idx in v.groupby(col).groups.items():
                rows.append({"модель": name, "срез": title, "значение": str(key),
                             **metric_row(np.asarray(pred)[v.index.get_indexer(idx)], v.loc[idx, "units_per_month"])})
    return pd.DataFrame(rows)


def batch_risk_eval(pred, y, pack) -> dict:
    picked = 2 * pred >= pack
    fail = picked & (2 * y < pack)
    return {"прошли бы в план": int(picked.sum()), "из них провал партии": int(fail.sum()),
            "доля провалов,%": float(100 * fail.sum() / max(picked.sum(), 1))}


def calibration_table(prob, outcome, name, bins=10) -> pd.DataFrame:
    edges = np.unique(np.quantile(prob, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    t = pd.DataFrame({"bin": b, "p": prob, "y": outcome}).groupby("bin").agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    t.insert(0, "показатель", name)
    return t


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def ece(p, y, bins=10):
    t = calibration_table(p, y, "x", bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum())


# --------------------------------------------------------------------------- main
def write_outputs(F: dict, A: pd.DataFrame, test: pd.DataFrame, val: pd.DataFrame, sub: Path, review: Path,
                  q_fmt: dict, q_glob: np.ndarray, sigma_all: float) -> pd.DataFrame:
    """From predictions of all 120,000 pairs (A["pred"], risk, p_repeat) write forecast.csv, categories.csv,
    plan.csv and pair_risk.csv into `sub` (+ all_pairs_pred.csv, no_movement_check.csv into `review`).
    Shared by solution.py and finalists.py, so every candidate model gets exactly the same plan logic."""
    sub.mkdir(parents=True, exist_ok=True)
    review.mkdir(parents=True, exist_ok=True)
    o = F["outlets"]
    A["risk_lognormal"] = lognormal_risk(np.log1p(A["pred"].to_numpy()), A["min_pack"].to_numpy(float), sigma_all)
    lo = A["format"].map(lambda f: q_fmt.get(f, q_glob)[0])
    hi = A["format"].map(lambda f: q_fmt.get(f, q_glob)[1])
    A["low_80"] = np.expm1(np.clip(np.log1p(A["pred"]) + lo, 0, None))
    A["high_80"] = np.expm1(np.log1p(A["pred"]) + hi)

    # forecast for the 4,000 test pairs
    T = test.merge(A, on=["outlet_id", "sku_id"], how="left")
    assert len(T) == 4000 and T["pred"].notna().all()
    T[["outlet_id", "sku_id"]].assign(units_per_month=T["pred"]).to_csv(sub / "forecast.csv", index=False, encoding="utf-8")

    # categories for all 120,000 pairs: per SKU, quintiles of predicted demand among non-chain outlets; chains = KA
    A["category"] = ""
    for sku, idx in A[A["format"] != "сеть (KA)"].groupby("sku_id").groups.items():
        r = A.loc[idx, "pred"].rank(method="first")
        A.loc[idx, "category"] = sku + "_C" + (pd.qcut(r, 5, labels=False) + 1).astype(int).astype(str)
    ka = A["format"] == "сеть (KA)"
    A.loc[ka, "category"] = A.loc[ka, "sku_id"] + "_KA"
    A[["outlet_id", "sku_id", "category"]].to_csv(sub / "categories.csv", index=False, encoding="utf-8")
    # all 120,000 pair predictions (local only, has ids): used by category_check.py for the 3/4/5/6 comparison
    A[["outlet_id", "sku_id", "pred", "category"]].round({"pred": 4}).to_csv(review / "all_pairs_pred.csv", index=False, encoding="utf-8")

    # ---- plan
    pair = F["pair"]
    hist_pairs = set(zip(F["ship"]["outlet_id"], F["ship"]["sku_id"]))  # any document, incl. 0-unit rows
    val_pairs = set(zip(val["outlet_id"], val["sku_id"]))
    # stocked pairs: "current", or "do_not_sell" when the SKU sits without movement (see no_movement())
    cur = pair.merge(o[["outlet_id", "rep_id"]], on="outlet_id").merge(F["skus"][["sku_id", "price_kzt", "weight_kg", "min_pack"]], on="sku_id")
    stall, stall_check = no_movement(F, HIST_END)
    stall_check.to_csv(review / "no_movement_check.csv", index=False, encoding="utf-8")
    cur = cur.merge(stall, on=["outlet_id", "sku_id"], how="left")
    cur["stall_reason"] = cur["stall_reason"].fillna("")
    cur["units"] = cur["rate_pair"]
    cur["action"] = np.where(cur["stall_reason"] != "", "do_not_sell", "current")
    cur["reason"] = np.where(
        cur["action"] == "current",
        "отгружается: " + cur["n_ship"].astype(str) + " отгрузок, ~" + cur["units"].round(1).astype(str)
        + " шт./мес. (поставки, не продажи с полки)",
        cur["stall_reason"])

    # new placements: every pair the rules allow (organisers' answers 4-5): no document in the 12-month history and
    # not a val pair; test pairs are allowed but not required. S3 value = monthly sales if min_pack sells in
    # 2 months, else minus one pack.
    test_keys = set(zip(test["outlet_id"], test["sku_id"]))
    keys = list(zip(A["outlet_id"], A["sku_id"]))
    open_pair = np.array([(k not in hist_pairs) and (k not in val_pairs) for k in keys])
    E = A[open_pair].drop(columns=["rep_id"], errors="ignore").merge(
        o[["outlet_id", "rep_id"]].rename(columns={"rep_id": "rep"}), on="outlet_id")
    E["is_test"] = [(a_, b_) in test_keys for a_, b_ in zip(E["outlet_id"], E["sku_id"])]
    E["expected_2m"] = 2 * E["pred"]
    E["min_pack_gap"] = np.maximum(0, E["min_pack"] - E["expected_2m"])
    E["expected_value_kzt"] = ((1 - E["risk_min_pack"]) * E["pred"] * E["price_kzt"]
                               - E["risk_min_pack"] * E["min_pack"] * E["price_kzt"])
    # flags and reasons are columns of E itself, so sorting later cannot misalign them
    E["in_hist"] = [(a, b) in hist_pairs for a, b in zip(E["outlet_id"], E["sku_id"])]
    E["in_val"] = [(a, b) in val_pairs for a, b in zip(E["outlet_id"], E["sku_id"])]
    E["reject"] = np.select(
        [E["in_val"], E["in_hist"], E["min_pack_gap"] > 0, E["risk_min_pack"] >= RISK_DNS, E["expected_value_kzt"] <= 0],
        ["пара из val — не предлагается", "в истории есть документ по паре (0 шт.) — не новая постановка",
         "за 2 мес. не наберёт min_pack: не хватает ~" + E["min_pack_gap"].round(1).astype(str) + " шт.",
         "риск не продать min_pack " + (100 * E["risk_min_pack"]).round(0).astype(int).astype(str) + "% (обученная вероятность)",
         "ожидаемая польза ≤ 0: риск × стоимость партии больше ожидаемой выручки"], default="")
    E = E.sort_values(["rep", "expected_value_kzt"], ascending=[True, False])
    eligible = E["reject"] == ""
    E["rank_in_rep"] = np.nan
    E.loc[eligible, "rank_in_rep"] = E[eligible].groupby("rep").cumcount() + 1
    is_new = eligible & (E["rank_in_rep"] <= MAX_NEW_PER_REP)
    # do_not_sell only where we expect the pack NOT to sell; reserve and non-new pairs stay out of the plan
    is_dns = ((E["min_pack_gap"] > 0) | (E["risk_min_pack"] >= RISK_DNS)) & ~E["in_val"] & ~E["in_hist"]
    E["action"] = np.select([is_new.to_numpy(), is_dns.to_numpy()], ["new", "do_not_sell"], default="reserve")
    E["reason"] = np.select(
        [is_new.to_numpy(), (E["action"] == "do_not_sell").to_numpy(), eligible.to_numpy()],
        ["топ-" + E["rank_in_rep"].fillna(0).astype(int).astype(str) + " ТП по ожидаемой пользе: "
         + E["expected_value_kzt"].round(0).astype(int).astype(str) + " ₸/мес. с учётом риска партии",
         E["reject"],
         "проходит, но вне топ-15 ТП (резерв; не в плане)"],
        default=E["reject"] + " (не в плане)")
    E = E.rename(columns={"rep": "rep_id_plan"})
    E["units"] = E["pred"]
    newp = E[E["action"].isin(["new", "do_not_sell"])].assign(rep_id=lambda x: x["rep_id_plan"])
    cols = ["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]
    plan = pd.concat([cur.assign(amount_kzt=0.0, kg=0.0)[cols], newp.assign(amount_kzt=0.0, kg=0.0)[cols]], ignore_index=True)
    # organisers check amount_kzt = units × price and kg = units × weight: compute both from the rounded units
    plan["units"] = plan["units"].round(2)
    plan = plan.drop(columns=["amount_kzt", "kg"]).merge(F["skus"][["sku_id", "price_kzt", "weight_kg"]], on="sku_id", how="left")
    plan["amount_kzt"] = (plan["units"] * plan["price_kzt"]).round(2)
    plan["kg"] = (plan["units"] * plan["weight_kg"]).round(4)
    plan = plan[cols]
    plan.to_csv(sub / "plan.csv", index=False, encoding="utf-8")
    assert plan[plan["action"] == "new"].groupby("rep_id").size().max() <= MAX_NEW_PER_REP
    assert not plan.duplicated(["outlet_id", "sku_id"]).any()
    chk = E[E["action"] == "do_not_sell"]
    assert ((chk["min_pack_gap"] > 0) | (chk["risk_min_pack"] >= RISK_DNS)).all() and not chk["in_hist"].any()
    chk = E[E["action"] == "new"]
    assert (chk["min_pack_gap"] == 0).all() and (chk["risk_min_pack"] < RISK_DNS).all() and (chk["expected_value_kzt"] > 0).all()
    E["amount_kzt"] = E["units"].round(2) * E["price_kzt"]
    E["kg"] = E["units"].round(2) * E["weight_kg"]

    risk_cols = ["outlet_id", "sku_id", "rep_id_plan", "type", "format", "group", "price_kzt", "min_pack", "capacity",
                 "per_sku_capacity", "hist_share_norm", "pred", "pred_capacity_share", "pred_hurdle_gbm", "low_80",
                 "high_80", "expected_2m", "min_pack_gap", "p_repeat", "risk_min_pack", "risk_lognormal",
                 "expected_value_kzt", "amount_kzt", "kg", "is_test", "action", "reason"]
    E[risk_cols].rename(columns={"rep_id_plan": "rep_id"}).to_csv(sub / "pair_risk.csv", index=False, encoding="utf-8")
    return plan


def run(data: Path, out_dir: Path) -> None:
    t0 = time.time()
    np.random.seed(SEED)
    review, sub = out_dir / "review", out_dir / "submission"
    review.mkdir(parents=True, exist_ok=True)
    sub.mkdir(parents=True, exist_ok=True)

    F = fe.build(data)
    audit = fe.audit(F["ship"], F["outlets"], F["skus"], data)
    audit.to_csv(review / "data_audit.csv", index=False, encoding="utf-8")
    print(audit.to_string(index=False), flush=True)

    val = pd.read_csv(data / "val_pairs.csv", encoding="utf-8-sig", dtype=STR)
    test = pd.read_csv(data / "test_pairs.csv", encoding="utf-8-sig", dtype=STR)
    val["fold"] = val["outlet_id"].map(fold_of)
    assert (val["fold"] == val["outlet_id"].map(common_fold_of)).all()
    assert val["fold"].value_counts().sort_index().tolist() == [341, 446, 464, 374, 375]

    # outlet × SKU factorisation of the history; rank/L2 chosen on held-out history cells only
    mf_rank, mf_lambda, mf_grid = choose_mf(F)
    mf_grid.to_csv(review / "mf_history_tuning.csv", index=False)
    mf = HistoryMF().fit(F, mf_rank, mf_lambda)
    print(f"factorisation: rank={mf_rank} lambda={mf_lambda} ({time.time() - t0:.0f}s)", flush=True)

    big_outlets = set(F["ship"].loc[F["ship"]["is_big"], "outlet_id"])
    v = fe.add_model_columns(fe.pair_frame(F, val))
    v["l_mf"] = mf.predict(v)
    v["new_outlet"] = np.where(v["is_new_outlet"], "новая точка", "работает >3 мес.")
    v["big_batch"] = np.where(v["outlet_id"].isin(big_outlets), "точка с крупными партиями (is_big)", "без крупных партий")
    y = v["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    folds = v["fold"].to_numpy()
    pack = v["min_pack"].to_numpy(float)

    # ---- OOF: outer loop over the 5 shared folds
    names = [n + sfx for sfx in ("", "_nocap", "_nomf") for n in ("capacity_share", "hurdle_gbm", "blend")]
    oof = {n: np.zeros(len(v)) for n in names}
    oof_p_pos = np.zeros(len(v))
    oof_risk = np.zeros(len(v))
    oof_risk_ln = np.zeros(len(v))
    params, train_fit = [], []
    for k in range(N_FOLDS):
        tr, ho = folds != k, folds == k
        dtr, dho = v[tr].reset_index(drop=True), v[ho].reset_index(drop=True)
        for suffix, cols in (("", fe.ALL_FEATURES), ("_nocap", fe.ABLATION_FEATURES), ("_nomf", fe.NO_MF_FEATURES)):
            p, m1, m2 = fit_family(dtr, ly[tr], folds[tr], cols)
            preds, ppos = predict_family(p, m1, m2, dho)
            for n, lp in preds.items():
                oof[n + suffix][ho] = np.expm1(np.clip(lp, 0, None))
            if suffix == "":
                oof_p_pos[ho] = ppos
                sigma = float(np.std(p["inner_resid"]))
                oof_risk_ln[ho] = lognormal_risk(preds["blend"], pack[ho], sigma)
                ins, _ = predict_family(p, m1, m2, dtr)
                train_fit.append({"fold": k, "train_ошибка×": float(np.exp(mae_log(ins["blend"], ly[tr]))),
                                  "holdout_ошибка×": float(np.exp(mae_log(preds["blend"], ly[ho])))})
            params.append({"fold": k, "features": {"": "все", "_nocap": "без ёмкости/доли", "_nomf": "без факторизации"}[suffix],
                           "lad_alpha": p["alpha"], "gbm_trees": p["trees"], "w_capacity_share": p["w_capacity_share"]})
        D, rm = fit_risk(dtr, y[tr])
        oof_risk[ho] = rm.predict_proba(D.transform(dho))
        print(f"fold {k}: train={int(tr.sum())} holdout={int(ho.sum())} {params[-3]} {time.time() - t0:.0f}s", flush=True)

    oof["starter_clean"] = starter_clean(F, v)

    # ---- comparison (same metric as src/common/evaluate.py)
    comp = pd.DataFrame([{"модель": n, **metric_row(p, y), **batch_risk_eval(p, y, pack)} for n, p in oof.items()])
    comp = comp.sort_values("MAE_log1p").reset_index(drop=True)
    comp.to_csv(review / "model_comparison.csv", index=False, encoding="utf-8")
    print(comp.round(3).to_string(index=False), flush=True)

    # selection rule fixed in advance: blend unless a single model is better on OOF; the nocap
    # ablations and the starter are references and are never selected.
    candidates = ["blend", "capacity_share", "hurdle_gbm"]
    selected = min(candidates, key=lambda n: float(comp.loc[comp["модель"] == n, "MAE_log1p"].iloc[0]))
    pred_sel = oof[selected]
    pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "fold": v["fold"],
                  "units_per_month": pred_sel}).to_csv(review / "oof.csv", index=False, encoding="utf-8")
    for n, p in oof.items():
        pd.DataFrame({"outlet_id": v["outlet_id"], "sku_id": v["sku_id"], "pred": p}).to_csv(
            review / f"oof_pred_{n}.csv", index=False, encoding="utf-8")

    seg = segment_table(v, {k: oof[k] for k in ["starter_clean", "capacity_share", "hurdle_gbm", "blend",
                                                 "blend_nocap", "blend_nomf"]})
    seg.to_csv(review / "segments.csv", index=False, encoding="utf-8")
    pd.DataFrame(params).to_csv(review / "fold_params.csv", index=False)
    pd.DataFrame(train_fit).to_csv(review / "overfit_check.csv", index=False)

    # ---- calibration of probabilities (OOF)
    fail = (2 * y < pack).astype(float)
    cal = pd.concat([calibration_table(oof_risk, fail, "риск партии: логистическая модель"),
                     calibration_table(oof_risk_ln, fail, "риск партии: из точечного прогноза (лог-норм.)"),
                     calibration_table(oof_p_pos, (y > 0).astype(float), "P(повторный заказ, y>0)", 5)])
    cal.to_csv(review / "calibration.csv", index=False, encoding="utf-8")
    base_rate = np.zeros(len(v))
    for k in range(N_FOLDS):
        base_rate[folds == k] = fail[folds != k].mean()
    prob_summary = pd.DataFrame([
        {"показатель": "риск партии: логистическая модель", "Brier": brier(oof_risk, fail), "ECE": ece(oof_risk, fail)},
        {"показатель": "риск партии: из точечного прогноза", "Brier": brier(oof_risk_ln, fail), "ECE": ece(oof_risk_ln, fail)},
        {"показатель": "риск партии: доля провалов в обучении (константа)", "Brier": brier(base_rate, fail), "ECE": np.nan},
        {"показатель": "P(y>0)", "Brier": brier(oof_p_pos, (y > 0).astype(float)), "ECE": ece(oof_p_pos, (y > 0).astype(float), 5)},
    ])
    prob_summary.to_csv(review / "probability_quality.csv", index=False, encoding="utf-8")
    print(prob_summary.round(4).to_string(index=False), flush=True)
    risk_rule = {}
    for thr in [0.3, 0.4, 0.5, 0.6]:
        ok = (oof_risk < thr) & (2 * pred_sel >= pack)
        risk_rule[thr] = {"предложено": int(ok.sum()), "провалов,%": float(100 * fail[ok].mean()) if ok.any() else np.nan}
    pd.DataFrame(risk_rule).T.rename_axis("порог риска").to_csv(review / "risk_rule.csv", encoding="utf-8")

    # empirical 80% interval in log1p space from OOF residuals, per format (min 30 obs, else global)
    res = np.log1p(y) - np.log1p(pred_sel)
    q_glob = np.quantile(res, [0.1, 0.9])
    q_fmt = {f: np.quantile(res[v["format"] == f], [0.1, 0.9]) if (v["format"] == f).sum() >= 30 else q_glob
             for f in v["format"].unique()}

    # ---- top misses
    miss = v[["outlet_id", "sku_id", "type", "format", "group", "min_pack", "units_per_month", "capacity", "m1_hist",
              "n_sku", "is_new_outlet"]].copy()
    miss["pred"] = pred_sel
    miss = miss.merge(F["skus"][["sku_id", "name"]], on="sku_id")
    miss["abs_log_err"] = np.abs(np.log1p(miss["pred"]) - np.log1p(miss["units_per_month"]))
    miss.sort_values("abs_log_err", ascending=False).head(10).to_csv(review / "top_misses.csv", index=False, encoding="utf-8")

    # ---- final fit on all 2,000 answers (tuning by CV over the 5 folds), predict all pairs
    p_all, m1, m2 = fit_family(v, ly, folds, fe.ALL_FEATURES)
    D_r, risk_m = fit_risk(v, y)
    sigma_all = float(np.std(p_all["inner_resid"]))
    params.append({"fold": "final", "features": "все", "lad_alpha": p_all["alpha"], "gbm_trees": p_all["trees"],
                   "w_capacity_share": p_all["w_capacity_share"]})
    pd.DataFrame(params).to_csv(review / "fold_params.csv", index=False)
    o = F["outlets"]
    allp = o[["outlet_id"]].merge(F["skus"][["sku_id"]], how="cross")
    A = fe.add_model_columns(fe.pair_frame(F, allp))
    A["l_mf"] = mf.predict(A)
    preds, ppos = predict_family(p_all, m1, m2, A)
    A["pred"] = np.expm1(np.clip(preds[selected], 0, None))
    A["pred_capacity_share"] = np.expm1(np.clip(preds["capacity_share"], 0, None))
    A["pred_hurdle_gbm"] = np.expm1(np.clip(preds["hurdle_gbm"], 0, None))
    A["p_repeat"] = ppos
    A["risk_min_pack"] = risk_m.predict_proba(D_r.transform(A))
    plan = write_outputs(F, A, test, val, sub, review, q_fmt, q_glob, sigma_all)
    F["grid"][["outlet_id", "format", "group", "area_m2_imp", "checkouts_imp", "is_new_outlet", "active_months",
               "n_sku", "raw_cap", "fmt_group_med", "strength_group", "size_index", "expected_cap", "capacity",
               "per_sku_capacity"]].round(4).to_csv(sub / "capacity.csv", index=False, encoding="utf-8")

    # coverage of the interval on OOF (in-sample for the residual quantiles: indicative only)
    cover = float(np.mean((np.log1p(y) >= np.log1p(pred_sel) + v["format"].map(lambda f: q_fmt[f][0])) &
                          (np.log1p(y) <= np.log1p(pred_sel) + v["format"].map(lambda f: q_fmt[f][1]))))
    info = {"seed": SEED, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "platform": platform.platform(), "runtime_sec": round(time.time() - t0, 1), "selected": selected,
            "final_params": {k: p_all[k] for k in ["alpha", "trees", "w_capacity_share"]},
            "mf_rank": mf_rank, "mf_lambda": mf_lambda,
            "sigma_log_resid": sigma_all, "oof_interval80_coverage": cover,
            "plan_counts": plan["action"].value_counts().to_dict(),
            "new_per_rep_max": int(plan[plan["action"] == "new"].groupby("rep_id").size().max()),
            "reps_with_new": int(plan[plan["action"] == "new"]["rep_id"].nunique())}
    (review / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    run(a.data, a.out)


if __name__ == "__main__":
    main()
