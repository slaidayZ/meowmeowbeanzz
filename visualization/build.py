"""Team page: the submission (A + V 45/55) and the strong models it was compared with.

  python run.py --data data --out submission      # first: model outputs in src/*/review, src/*/submission
  python visualization/build.py --data data       # then: visualization/index.html (open in a browser)

Models on the page: A + V 45/55 (the submission), Kami + V 50/50 and Kami (from branch `ками`, if it is
fetched; not submitted: training takes over an hour), V v4, A, and the starter as a reference line.
Reads only local files and git. The page contains outlet and SKU identifiers: index.html is git-ignored,
do not commit it.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC / "common"))
from folds import fold_of  # noqa: E402

STR = {"outlet_id": str, "sku_id": str, "rep_id": str}
K = ["outlet_id", "sku_id"]
KAMI_DIR = "team/kami/xcelerate-metrix/reports/"
KAMI_FILES = {"oof": "models/validation_predictions.csv", "test": "models/test_predictions.csv"}

SUB = "А + В 45/55 (сдача)"
MODELS = [
    (SUB, "#2e7d4f", "в сдаче: run.py, 45% модели А + 55% модели В в ln(1+y); запуск ~5 мин"),
    ("Ками + В 50/50", "#7a4fa0", "точнее на val, но обучение Ками на CatBoost/XGBoost идёт больше часа при лимите 30 мин — не взяли"),
    ("Ками", "#a58bc4", "CatBoost + XGBoost с переносом между товарами (ветка «ками»)"),
    ("В v4", "#2f6f8f", "темп пары с ритмом заказов + профиль точки + похожие точки (ridge + kNN)"),
    ("А", "#b07d16", "ёмкость точки × доля товара + факторизация «точка × товар»"),
    ("Стартер", "#999999", "ориентир: стартовое решение организаторов на очищенных данных"),
]


def records(df: pd.DataFrame, digits: int = 3) -> dict:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(digits)
    df = df.astype(object).where(df.notna(), None)
    return {"cols": list(df.columns), "rows": df.to_numpy().tolist()}


def packed(df: pd.DataFrame, digits: int = 2) -> dict:
    """records() with dictionary-encoded text columns (the page unpacks them): keeps big tables small."""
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


def mix(a, b, wa):
    return np.expm1(wa * np.log1p(np.asarray(a, float)) + (1 - wa) * np.log1p(np.asarray(b, float)))


def err(p, y) -> float:
    return float(np.exp(np.mean(np.abs(np.log1p(np.asarray(p, float)) - np.log1p(np.asarray(y, float))))))


def git(*args: str) -> bytes | None:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def kami(ref: str) -> dict | None:
    out = {}
    for k, rel in KAMI_FILES.items():
        b = git("show", f"{ref}:{KAMI_DIR}{rel}")
        if b is None:
            print(f"Kami: {ref} not found (git fetch origin {ref.split('/')[-1]}) - page without Kami")
            return None
        out[k] = pd.read_csv(io.BytesIO(b), dtype=STR)
    return out


def need(path: Path) -> Path:
    if not path.exists():
        sys.exit(f"нет {path.relative_to(ROOT)}: сначала запустите  python run.py --data data --out submission")
    return path


def s3_val(v: pd.DataFrame, lab: str) -> tuple[float, int]:
    """Organiser S3 on val pairs: top-15 per rep by expected revenue among pairs whose 2-month forecast covers min_pack."""
    pr = v[lab].to_numpy(float)
    d = v.assign(_v=pr * v["price"])[2 * pr >= v["pack"]].sort_values("_v", ascending=False).groupby("rep_id").head(15)
    ok = 2 * d["y"] >= d["pack"]
    s = np.where(ok, 2 * d["y"] * d["price"], -d["pack"] * d["price"])  # 2 months of sales, else the pack cost
    return float(s.sum() / 1e6), int((~ok).sum())


def val_tables(data: Path, labs: list, km: dict | None, skus, outlets):
    v = pd.read_csv(data / "val_pairs.csv", dtype=STR).merge(outlets[["outlet_id", "type", "rep_id", "opened_at", "is_key_account"]], on="outlet_id")
    v = v.merge(skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id")
    v["y"], v["price"], v["pack"] = (v[c].astype(float) for c in ("units_per_month", "price_kzt", "min_pack"))
    get = lambda f: v[K].merge(pd.read_csv(need(f), dtype=STR), on=K, how="left")["pred"].astype(float).to_numpy()  # noqa: E731
    v["А"] = get(SRC / "model_a" / "review" / "oof_pred_blend.csv")
    v["В v4"] = get(SRC / "model_v" / "review" / "oof_v4_knn.csv")
    v["Стартер"] = get(SRC / "model_a" / "review" / "oof_pred_starter_clean.csv")
    v[SUB] = mix(v["А"], v["В v4"], 0.45)
    if km is not None:
        v["Ками"] = v[K].merge(km["oof"][K + ["prediction"]], on=K, how="left")["prediction"].astype(float).to_numpy()
        v["Ками + В 50/50"] = mix(v["Ками"], v["В v4"], 0.5)
    assert v[labs].notna().all().all()
    fold = v["outlet_id"].map(fold_of).to_numpy()
    ly = np.log1p(v["y"].to_numpy())
    base = [err(v[SUB][fold == k], v["y"][fold == k]) for k in range(5)]
    rows, folds = [], []
    for lab, _, note in [m for m in MODELS if m[0] in labs]:
        pr = v[lab].to_numpy(float)
        fe = [err(pr[fold == k], v["y"].to_numpy()[fold == k]) for k in range(5)]
        sel = 2 * pr >= v["pack"].to_numpy()
        s3, fails = s3_val(v, lab)
        rows.append({"модель": lab, "ошибка×": err(pr, v["y"]), "MAE_log1p": float(np.mean(np.abs(np.log1p(pr) - ly))),
                     "худшая часть": max(fe), "лучше сдачи, частей из 5": "—" if lab == SUB else int(sum(a < b for a, b in zip(fe, base))),
                     "WAPE,%": float(100 * np.abs(pr - v["y"]).sum() / v["y"].sum()), "прогноз/факт": float(pr.sum() / v["y"].sum()),
                     "±30%, %": float(100 * (np.abs(pr - v["y"]) <= 0.3 * v["y"]).mean()),
                     "провалы партии,%": float(100 * (2 * v["y"].to_numpy()[sel] < v["pack"].to_numpy()[sel]).mean()),
                     "S3 на val, млн ₸": s3, "провалов в S3": fails, "что это": note})
        folds += [{"модель": lab, "часть": k, "ошибка×": e} for k, e in enumerate(fe)]
    v["точка"] = np.where(v["opened_at"].notna(), "новая (открыта в 2026)", "старая")
    v["сеть"] = np.where(v["is_key_account"].astype(str) == "1", "сеть", "не сеть")
    seg = []
    for by, name in (("group", "товарная группа"), ("type", "тип точки"), ("точка", "новая точка"), ("сеть", "сеть")):
        for g, h in v.groupby(by):
            seg.append({"срез": name, "значение": g, "пар": len(h), **{lab: err(h[lab], h["y"]) for lab in labs},
                        f"прогноз/факт {SUB}": float(h[SUB].sum() / h["y"].sum())})
    pairs = v[K + ["rep_id", "type", "group", "y"] + labs].rename(columns={"y": "факт"})
    pairs["|ошибка| сдачи, раз"] = np.exp(np.abs(np.log1p(pairs[SUB]) - np.log1p(pairs["факт"])))
    return pd.DataFrame(rows), pd.DataFrame(folds), pd.DataFrame(seg), pairs


def test_tables(data: Path, labs: list, km: dict | None, sub_fc: pd.DataFrame, skus, outlets):
    t = pd.read_csv(data / "test_pairs.csv", dtype=STR)[K]
    g = lambda df: t.merge(df, on=K, how="left")["units_per_month"].astype(float).to_numpy()  # noqa: E731
    t["А"] = g(pd.read_csv(need(SRC / "model_a" / "submission" / "forecast.csv"), dtype=STR))
    t["В v4"] = g(pd.read_csv(need(SRC / "model_v" / "submission" / "forecast.csv"), dtype=STR))
    t[SUB] = mix(t["А"], t["В v4"], 0.45)
    if km is not None:
        t["Ками"] = g(km["test"])
        t["Ками + В 50/50"] = mix(t["Ками"], t["В v4"], 0.5)
    check = float(np.abs(g(sub_fc) - t[SUB]).max())
    labs = [x for x in labs if x != "Стартер"]
    t = t.merge(skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id").merge(outlets[["outlet_id", "rep_id", "type"]], on="outlet_id")
    lb = np.log1p(t[SUB])
    rows = []
    for lab in labs:
        p = t[lab]
        rows.append({"модель": lab, "средний прогноз": float(p.mean()), "медиана": float(p.median()),
                     "наберут партию за 2 мес., %": float(100 * (2 * p >= t["min_pack"].astype(float)).mean()),
                     "потенциал, млн ₸/мес": float((p * t["price_kzt"].astype(float)).sum() / 1e6),
                     "отличие от сдачи, раз": float(np.exp(np.mean(np.abs(np.log1p(p) - lb)))),
                     "корреляция log со сдачей": float(np.corrcoef(np.log1p(p), lb)[0, 1])})
    grp = t.groupby("group")[labs].mean().reset_index().rename(columns={"group": "группа"})
    return pd.DataFrame(rows), grp, t[K + ["rep_id", "type", "group"] + labs], check


def checks(sub: dict, data: Path, skus, outlets) -> pd.DataFrame:
    """Organiser rules (Q&A) on the submission files."""
    val = pd.read_csv(data / "val_pairs.csv", dtype=STR)
    test = pd.read_csv(data / "test_pairs.csv", dtype=STR)
    ship = pd.read_csv(data / "shipments.csv", dtype=STR, usecols=["outlet_id", "sku_id"])
    f, c, p = sub["forecast"], sub["categories"], sub["plan"]
    ka = set(outlets.loc[outlets["is_key_account"].astype(str) == "1", "outlet_id"])
    new = p[p["action"] == "new"].merge(outlets[["outlet_id", "rep_id"]], on="outlet_id", suffixes=("", "_o"))
    hist = set(zip(ship["outlet_id"], ship["sku_id"]))
    y = p.merge(skus[["sku_id", "price_kzt", "weight_kg"]], on="sku_id")
    u = y["units"].astype(float)
    damt = (y["amount_kzt"].astype(float) - u * y["price_kzt"].astype(float)).abs()
    dkg = (y["kg"].astype(float) - u * y["weight_kg"].astype(float)).abs()
    nc = c[~c["outlet_id"].isin(ka)].groupby("sku_id")["category"].nunique()
    per_rep = new.groupby("rep_id").size()
    in_hist = sum(k in hist for k in zip(new["outlet_id"], new["sku_id"]))
    in_val = len(new.merge(val[K], on=K))
    fv = f["units_per_month"].astype(float)
    rows = [
        ("forecast.csv: все test-пары", f"{len(f.merge(test[K], on=K))} из {len(test)}", len(f.merge(test[K], on=K)) == len(test) == len(f)),
        ("forecast.csv: без пропусков и минусов", f"пропусков {int(fv.isna().sum())}, минусов {int((fv < 0).sum())}", fv.notna().all() and (fv >= 0).all()),
        ("categories.csv: все 120 000 пар, без дублей", f"{len(c)} строк, дублей {int(c.duplicated(K).sum())}", len(c) == 120000 and not c.duplicated(K).any()),
        ("categories.csv: ≤ 6 категорий на товар + 1 для сетей",
         f"не сети: {nc.min()}–{nc.max()} на товар; у сетей {c[c['outlet_id'].isin(ka)].groupby('sku_id')['category'].nunique().max()}", nc.max() <= 6),
        ("plan.csv: new ≤ 15 на ТП", f"{per_rep.min()}–{per_rep.max()} у {new['rep_id'].nunique()} ТП", per_rep.max() <= 15),
        ("plan.csv: new только у своего ТП", f"чужих {int((new['rep_id'] != new['rep_id_o']).sum())}", (new["rep_id"] == new["rep_id_o"]).all()),
        ("plan.csv: new без отгрузок в истории", f"с историей {in_hist}", in_hist == 0),
        ("plan.csv: new не из val", f"из val {in_val}", in_val == 0),
        ("plan.csv: amount_kzt = units × цена", f"расхождений {int((damt > 0.01).sum())}", (damt <= 0.01).all()),
        ("plan.csv: kg = units × вес", f"макс. отличие {dkg.max():.4f} кг (округление до грамма)", dkg.max() < 0.001),
        ("plan.csv: без дублей пар", f"дублей {int(p.duplicated(K).sum())}", not p.duplicated(K).any()),
    ]
    return pd.DataFrame([{"правило": r, "результат": res, "ok": "✅" if ok else "❌"} for r, res, ok in rows])


def build(data: Path, sub_dir: Path, kami_ref: str, out: Path) -> None:
    skus = pd.read_csv(data / "skus.csv", dtype=STR)
    outlets = pd.read_csv(data / "outlets.csv", dtype=STR)
    reps = pd.read_csv(data / "reps.csv", dtype=STR)
    sub = {n: pd.read_csv(need(sub_dir / f"{n}.csv"), dtype=STR) for n in ("forecast", "categories", "categories_desc", "plan", "supervisor_summary")}
    km = kami(kami_ref)
    labs = [m[0] for m in MODELS if km is not None or not m[0].startswith("Ками")]
    val, folds, seg, vpairs = val_tables(data, labs, km, skus, outlets)
    tst, tgrp, tpairs, tcheck = test_tables(data, labs, km, sub["forecast"], skus, outlets)
    plan = sub["plan"].copy()
    for c in ("units", "amount_kzt", "kg"):
        plan[c] = plan[c].astype(float)
    plan = plan.merge(skus[["sku_id", "group"]], on="sku_id").merge(outlets[["outlet_id", "type"]], on="outlet_id")
    commit = (git("log", "-1", "--format=%h · %ad · %s", "--date=format:%d.%m %H:%M") or b"").decode("utf-8").strip()
    files = [x for x in (git("ls-files") or b"").decode("utf-8").splitlines() if not x.startswith("data/")]
    payload = {
        "commit": commit, "files": files, "models": [{"lab": l, "col": c, "note": n} for l, c, n in MODELS if l in labs],
        "testCheck": tcheck, "checks": records(checks(sub, data, skus, outlets)),
        "val": records(val), "folds": records(folds), "seg": records(seg), "vpairs": records(vpairs, 2),
        "test": records(tst), "tgrp": records(tgrp, 2), "tpairs": packed(tpairs, 2), "bt": None, "new": None, "newPairs": None,
        "plan": packed(plan, 2), "desc": records(sub["categories_desc"]), "sup": records(sub["supervisor_summary"]),
        "reps": [{"id": r.rep_id, "name": r.rep_name, "sv": r.supervisor_id} for r in reps.itertuples()],
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    blob = base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")  # page unpacks it itself
    out.write_text((HERE / "template.html").read_text(encoding="utf-8").replace("__DATA__", blob), encoding="utf-8")
    print(f"written {out} ({out.stat().st_size / 1e6:.1f} MB); submission forecast vs A+V 45/55 max diff {tcheck:.4f}")
    print(val[["модель", "ошибка×", "S3 на val, млн ₸"]].round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--submission", type=Path, default=ROOT / "submission")
    ap.add_argument("--kami-ref", default="origin/ками", help="git ref with Kami's model outputs (optional)")
    ap.add_argument("--out", type=Path, default=HERE / "index.html")
    a = ap.parse_args()
    build(a.data, a.submission, a.kami_ref, a.out)


if __name__ == "__main__":
    main()
