"""Full outputs (forecast, categories, plan, pair risk) for each of the four finalist models.

  python team/a/finalists.py --data data

The team has not chosen the final model yet. For each finalist the model is fitted on all 2,000 val answers exactly
as in solution.py (nested tuning by CV over the 5 shared folds) and predicts all 120,000 pairs; then the SAME code
(solution.write_outputs) builds forecast.csv, categories.csv, plan.csv and pair_risk.csv:
  blend            Смесь 1+2 (as solution.py; its files must equal team/a/submission/ byte for byte)
  capacity_share   Ёмкость × доля (part 1 of the same fit)
  blend_fm_hist    Смесь + FM по истории (candidates2.fm_hist feature added)
  blend_hier       Смесь + иерархическая поправка (group×format, SKU×format effects of inner-OOF residuals)
The batch-risk model is the same for all (it does not use the point forecast). The 80% interval comes from each
model's own OOF residuals (review/oof_pred_<model>.csv). Output: team/a/review/finalists/<model>/ (git-ignored).
Seed 42; the main submission is not changed.

Backtest on real shipments (no answers exist for the other 120,000 pairs): a "historical placement" is a pair whose
first document of any kind falls in month P (Jun–Sep 2026, so 6+ months without it before). Features are rebuilt from
the history up to the end of month P−1 (features.build(cutoff)), factorisation and FM are refitted on that history,
and the models fitted on val predict the pair; the answer is the mean monthly units in months P+1 and P+2 (zeros
included) — the same shape as the case (placement in December, answer = mean of January–February). Caveat: these
placements were chosen by the reps (selection bias) and the months are not January–February.
Writes review/finalists/backtest.csv (pairs) and backtest_summary.csv / backtest_groups.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "team" / "common"))
import features as fe  # noqa: E402
from candidates2 import NEW_FIELDS, apply_hier, fm_predict, fm_rows, hier_effects, train_fm  # noqa: E402
from factorization import HistoryMF, choose_mf  # noqa: E402
from solution import SEED, STR, fit_family, fit_risk, fold_of, predict_family, write_outputs  # noqa: E402

FINALISTS = {"blend": "Смесь 1+2", "capacity_share": "Ёмкость × доля",
             "blend_fm_hist": "Смесь + FM по истории", "blend_hier": "Смесь + иерархия"}


BACKTEST_MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]


def err(p, y):
    return float(np.exp(np.mean(np.abs(np.log1p(p) - np.log1p(y)))))


def placements(F: dict, month: str) -> pd.DataFrame:
    """Pairs first seen (any document) in `month`, with the answer = mean units of the two following months."""
    s = F["ship"][~F["ship"]["is_dup"]].copy()
    s["m"] = s["date"].str[:7]
    first = s.groupby(["outlet_id", "sku_id"])["m"].min()
    pairs = first[first == month].reset_index()[["outlet_id", "sku_id"]]
    p = pd.Period(month, "M")
    nxt = {str(p + 1), str(p + 2)}
    sales = F["ship"][F["ship"]["is_sale"]].copy()
    sales["m"] = sales["date"].str[:7]
    y = sales[sales["m"].isin(nxt)].groupby(["outlet_id", "sku_id"])["units"].sum() / 2
    pairs["units_per_month"] = pairs.set_index(["outlet_id", "sku_id"]).index.map(y).fillna(0).to_numpy()
    pairs["placed"] = month
    return pairs


def interval(v: pd.DataFrame, oof: np.ndarray):
    res = np.log1p(v["units_per_month"].to_numpy(float)) - np.log1p(oof)
    q_glob = np.quantile(res, [0.1, 0.9])
    q_fmt = {f: np.quantile(res[v["format"] == f], [0.1, 0.9]) if (v["format"] == f).sum() >= 30 else q_glob
             for f in v["format"].unique()}
    return q_fmt, q_glob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--review", type=Path, default=HERE / "review")
    a = ap.parse_args()
    np.random.seed(SEED)
    t0 = time.time()
    F = fe.build(a.data)
    val = pd.read_csv(a.data / "val_pairs.csv", encoding="utf-8-sig", dtype=STR)
    test = pd.read_csv(a.data / "test_pairs.csv", encoding="utf-8-sig", dtype=STR)
    val["fold"] = val["outlet_id"].map(fold_of)
    k_mf, lam_mf, _ = choose_mf(F)
    mf = HistoryMF().fit(F, k_mf, lam_mf)
    v = fe.add_model_columns(fe.pair_frame(F, val))
    v["l_mf"] = mf.predict(v)
    y = v["units_per_month"].to_numpy(float)
    ly = np.log1p(y)
    folds = v["fold"].to_numpy()
    allp = F["outlets"][["outlet_id"]].merge(F["skus"][["sku_id"]], how="cross")
    A = fe.add_model_columns(fe.pair_frame(F, allp))
    A["l_mf"] = mf.predict(A)
    D_r, risk_m = fit_risk(v, y)
    risk = risk_m.predict_proba(D_r.transform(A))
    print(f"features ready ({time.time() - t0:.0f}s)", flush=True)

    # base fit = solution.py's final fit
    p_all, m1, m2 = fit_family(v, ly, folds, fe.ALL_FEATURES)
    sigma = float(np.std(p_all["inner_resid"]))
    base, ppos = predict_family(p_all, m1, m2, A)
    logp = {"blend": base["blend"], "capacity_share": base["capacity_share"]}

    # FM on history -> extra feature
    hp = F["pair"][["outlet_id", "sku_id", "rate_outlet"]]
    enc, fm = train_fm(fm_rows(F, hp, np.log1p(hp["rate_outlet"].to_numpy()), 0, history=True), None)

    def fm_feature(d):
        q = fm_rows(F, d, np.zeros(len(d)), 1, history=False)
        for c in NEW_FIELDS:
            q[c] = "-"
        return fm_predict(enc, fm, q)

    v["l_fm_hist"] = fm_feature(v)
    A["l_fm_hist"] = fm_feature(A)
    p_fm, m1f, m2f = fit_family(v, ly, folds, fe.ALL_FEATURES + ["l_fm_hist"])
    logp["blend_fm_hist"] = predict_family(p_fm, m1f, m2f, A)[0]["blend"]
    print(f"fm_hist done ({time.time() - t0:.0f}s)", flush=True)

    # hierarchical correction of the base blend
    gf, sf = hier_effects(v, ly - p_all["inner_blend_log"])
    logp["blend_hier"] = base["blend"] + apply_hier(A, gf, sf)

    # ---- backtest on historical placements
    from solution import starter_clean
    bt = []
    for month in BACKTEST_MONTHS:
        cut = (pd.Period(month, "M") - 1).end_time.normalize()
        Fc = fe.build(a.data, cutoff=cut)
        P = placements(F, month)
        P = P[P["outlet_id"].isin(set(Fc["outlets"]["outlet_id"]))].reset_index(drop=True)
        Q = fe.add_model_columns(fe.pair_frame(Fc, P))
        Q["l_mf"] = HistoryMF().fit(Fc, k_mf, lam_mf).predict(Q)
        hpc = Fc["pair"][["outlet_id", "sku_id", "rate_outlet"]]
        enc_c, fm_c = train_fm(fm_rows(Fc, hpc, np.log1p(hpc["rate_outlet"].to_numpy()), 0, history=True), None)
        qf = fm_rows(Fc, Q, np.zeros(len(Q)), 1, history=False)
        for c in NEW_FIELDS:
            qf[c] = "-"
        Q["l_fm_hist"] = fm_predict(enc_c, fm_c, qf)
        bq, _ = predict_family(p_all, m1, m2, Q)
        out = Q[["outlet_id", "sku_id", "group", "format", "min_pack", "units_per_month", "placed"]].copy()
        out["blend"] = np.expm1(np.clip(bq["blend"], 0, None))
        out["capacity_share"] = np.expm1(np.clip(bq["capacity_share"], 0, None))
        out["blend_fm_hist"] = np.expm1(np.clip(predict_family(p_fm, m1f, m2f, Q)[0]["blend"], 0, None))
        out["blend_hier"] = np.expm1(np.clip(bq["blend"] + apply_hier(Q, gf, sf), 0, None))
        out["starter_clean"] = starter_clean(Fc, Q)
        bt.append(out)
        print(f"backtest {month}: {len(out)} placements, cutoff {cut.date()} ({time.time() - t0:.0f}s)", flush=True)
    bt = pd.concat(bt, ignore_index=True)
    (a.review / "finalists").mkdir(parents=True, exist_ok=True)
    bt.round(4).to_csv(a.review / "finalists" / "backtest.csv", index=False, encoding="utf-8")
    labels = {**FINALISTS, "starter_clean": "Стартер после очистки"}
    y_bt = bt["units_per_month"].to_numpy(float)
    rows, grp = [], []
    for m, lab in labels.items():
        pr = bt[m].to_numpy(float)
        pick = 2 * pr >= bt["min_pack"].to_numpy(float)
        fail = 2 * y_bt < bt["min_pack"].to_numpy(float)
        rows.append({"модель": lab, "пар": len(bt), "ошибка× (бэктест)": err(pr, y_bt),
                     "MAE_log1p (бэктест)": float(np.log(err(pr, y_bt))),
                     "WAPE,%": float(100 * np.abs(pr - y_bt).sum() / y_bt.sum()),
                     "в±30%,%": float(100 * np.mean((y_bt > 0) & (np.abs(pr - y_bt) <= 0.3 * y_bt))),
                     "прогноз/факт": float(pr.sum() / y_bt.sum()),
                     "провалы партии,%": float(100 * fail[pick].mean()) if pick.any() else np.nan,
                     **{f"ошибка× {mo}": err(pr[bt["placed"] == mo], y_bt[bt["placed"] == mo]) for mo in BACKTEST_MONTHS}})
        for g, h in bt.groupby("group"):
            grp.append({"модель": lab, "группа": g, "пар": len(h), "ошибка×": err(h[m], h["units_per_month"]),
                        "прогноз/факт": float(h[m].sum() / h["units_per_month"].sum())})
    pd.DataFrame(rows).round(4).to_csv(a.review / "finalists" / "backtest_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(grp).round(4).to_csv(a.review / "finalists" / "backtest_groups.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    for name, label in FINALISTS.items():
        AA = A.copy()
        AA["pred"] = np.expm1(np.clip(logp[name], 0, None))
        AA["pred_capacity_share"] = np.expm1(np.clip(base["capacity_share"], 0, None))
        AA["pred_hurdle_gbm"] = np.expm1(np.clip(base["hurdle_gbm"], 0, None))
        AA["p_repeat"] = ppos
        AA["risk_min_pack"] = risk
        oof = v[["outlet_id", "sku_id"]].merge(pd.read_csv(a.review / f"oof_pred_{name}.csv", dtype=STR),
                                               how="left")["pred"].astype(float).to_numpy()
        q_fmt, q_glob = interval(v, oof)
        out = a.review / "finalists" / name
        plan = write_outputs(F, AA, test, val, out, out, q_fmt, q_glob, sigma)
        print(f"{name} ({label}): {plan['action'].value_counts().to_dict()} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
