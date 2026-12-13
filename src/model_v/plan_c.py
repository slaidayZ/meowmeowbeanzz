"""В · план ТП на следующий месяц: current / new / do_not_sell + reason, сводка супервайзера.

new:  ожидаемая ценность постановки для S3 по распределению ошибки модели (OOF на val):
      y = expm1(m + e), e — остатки ln(1+y) − прогноз по группе товара;
      EV = E[2·y·цена · 1(2y ≥ партия)] − P(2y < партия) · партия·цена.
      Берём EV > 0, не больше 15 на ТП.
do_not_sell (a): стоящая пара молчит дольше K × её обычного интервала (ритм пары, иначе — точки);
                 K выбран на истории: срез 31.08, проверка, кто повторил заказ в сен–ноя.
do_not_sell (b): кандидаты, где P(за 2 мес. не продать партию) ≥ 0,7, хотя товар часто стоит у похожих.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HIST_END = pd.Timestamp("2026-11-29")
MAX_NEW = 15
MAX_KA_NEW = 5  # не больше 5 сетей среди new на ТП: прогноз сетей самый завышенный, а ассортимент сети решает центр
DNS_B_PER_REP = 10
P_FAIL_DNS = 0.7
DISC_DEFAULT = 0.965
TRIM = 0.05  # обрезка хвостов остатков; выбрана по симуляции S3 на val (см. plan_s3_simulation.csv)


# ---------------------------------------------------------------- распределение ошибки -> E[y], P(провал), EV
def pools_by_group(resid: np.ndarray, group: np.ndarray, trim: float = 0.0) -> dict:
    """Остатки по группе; trim — обрезка хвостов (квантили trim и 1−trim), чтобы редкие
    огромные удачи (корм для собак 133 шт. при прогнозе 13) не раздували среднее у крайних кандидатов."""
    def cl(e):
        return np.clip(e, *np.quantile(e, [trim, 1 - trim])) if trim > 0 else e
    return {g: cl(resid[group == g]) for g in np.unique(group)} | {"_all": cl(resid)}


def value_stats(m: np.ndarray, group: np.ndarray, pack: np.ndarray, uprice: np.ndarray, pools: dict):
    """m — прогноз ln(1+y) (медиана). Возвращает E[y], P(2y < партия), EV в тенге (S3)."""
    ey, pf, ev = np.zeros(len(m)), np.zeros(len(m)), np.zeros(len(m))
    for g in np.unique(group):
        ix = np.where(group == g)[0]
        e = pools.get(g, pools["_all"])
        for ch in np.array_split(ix, max(1, len(ix) // 5000)):
            Y = np.expm1(m[ch, None] + e[None, :]).clip(0)
            fail = 2 * Y < pack[ch, None]
            ey[ch] = Y.mean(1)
            pf[ch] = fail.mean(1)
            # правило организаторов: успех (2y ≥ партии) → продажи за МЕСЯЦ y·цена; провал → −стоимость партии
            ev[ch] = np.where(fail, -pack[ch, None], Y).mean(1) * uprice[ch]
    return ey, pf, ev


def s3_realized(y, pack, uprice):
    ok = 2 * y >= pack
    return np.where(ok, y * uprice, -pack * uprice), ok


def starter_pred(ship: pd.DataFrame, out: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Логика starter.ipynb на очищенных отгрузках: медиана q по товар × (тип | KA), откат на товар."""
    s = ship[~ship["is_dup"]]
    sales = s[s["is_sale"]]
    g = sales.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({"first": pd.to_datetime(g["date"].min()), "n_ship": g.size()})
    st["units"] = s.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st.index).clip(lower=0)
    months = (HIST_END.year - st["first"].dt.year) * 12 + (HIST_END.month - st["first"].dt.month) + 1
    st["q"] = st["units"] / months.clip(lower=1)
    st = st[st["n_ship"] >= 2].reset_index()
    cat = dict(zip(out["outlet_id"], np.where(out["is_key_account"] == 1, "KA", out["type"])))
    st["c"] = st["outlet_id"].map(cat)
    rate = st.groupby(["sku_id", "c"])["q"].median()
    f = pairs[["outlet_id", "sku_id"]].copy()
    f["c"] = f["outlet_id"].map(cat)
    p = pd.Series(rate.reindex(pd.MultiIndex.from_frame(f[["sku_id", "c"]])).to_numpy())
    return p.fillna(f["sku_id"].map(st.groupby("sku_id")["q"].median()).reset_index(drop=True)).fillna(0).to_numpy()


# ---------------------------------------------------------------- симуляция S3 на val
def simulate_s3(v: pd.DataFrame) -> pd.DataFrame:
    """v: rep_id, y, pack, uprice, pred_med, starter, ey, pf, ev (OOF). Топ-15 на ТП по каждому правилу."""
    rules = {
        "EV > 0 (наше)": (v["ev"] > 0, v["ev"]),
        "EV > 0 и риск ≤ 30%": ((v["ev"] > 0) & (v["pf"] <= 0.3), v["ev"]),
        "медиана: 2·прогноз ≥ партии, по тенге": (2 * v["pred_med"] >= v["pack"], v["pred_med"] * v["uprice"]),
        "медиана: все 15 по тенге": (pd.Series(True, index=v.index), v["pred_med"] * v["uprice"]),
        "стартер: 2·прогноз ≥ партии, по тенге": (2 * v["starter"] >= v["pack"], v["starter"] * v["uprice"]),
    }
    val_s3, ok = s3_realized(v["y"].to_numpy(), v["pack"].to_numpy(), v["uprice"].to_numpy())
    rows = []
    for name, (mask, score) in rules.items():
        d = v[mask].assign(score=score[mask], s3=val_s3[mask.to_numpy()], ok=ok[mask.to_numpy()])
        pick = d.sort_values("score", ascending=False).groupby("rep_id").head(MAX_NEW)
        rows.append({"правило": name, "постановок": len(pick), "провалов партии": int((~pick["ok"]).sum()),
                     "продажи, тыс ₸": pick.loc[pick["ok"], "s3"].sum() / 1e3,
                     "штраф, тыс ₸": pick.loc[~pick["ok"], "s3"].sum() / 1e3,
                     "S3 итого, тыс ₸": pick["s3"].sum() / 1e3,
                     "ожидали EV, тыс ₸": pick["ev"].sum() / 1e3})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- без движения по ритму
def rhythm_flags(sales: pd.DataFrame, asof: pd.Timestamp, k: float, min_days: int = 42) -> pd.DataFrame:
    s = sales[sales["date"] <= asof].sort_values(["outlet_id", "sku_id", "date"])
    s = s.assign(gap=s.groupby(["outlet_id", "sku_id"])["date"].diff().dt.days)
    g = s.groupby(["outlet_id", "sku_id"])
    p = g.agg(last=("date", "max"), n_ship=("date", "size"), gap=("gap", "median"),
              last_units=("units", "last")).reset_index()
    og = p[p["n_ship"] >= 2].groupby("outlet_id")["gap"].median()
    p["normal_gap"] = p["gap"].fillna(p["outlet_id"].map(og)).fillna(og.median())
    p["silence"] = (asof - p["last"]).dt.days
    p["flag"] = p["silence"] > np.maximum(k * p["normal_gap"], min_days)
    return p


def tune_rhythm(sales: pd.DataFrame, cut: pd.Timestamp = pd.Timestamp("2026-08-31")) -> tuple[float, pd.DataFrame]:
    later = sales[sales["date"] > cut].groupby(["outlet_id", "sku_id"]).size().rename("n_after")
    rows = []
    for k in (2, 3, 4, 6, 8):
        f = rhythm_flags(sales, cut, k).join(later, on=["outlet_id", "sku_id"])
        fl = f[f["flag"]]
        rows.append({"K": k, "помечено": len(fl), "из них повторили заказ в сен–ноя": int(fl["n_after"].notna().sum()),
                     "ложных пометок, %": 100 * fl["n_after"].notna().mean() if len(fl) else 0.0,
                     "ложных среди ≤3 отгрузок, %": 100 * fl.loc[fl["n_ship"] <= 3, "n_after"].notna().mean()})
    t = pd.DataFrame(rows)
    ok = t[t["ложных пометок, %"] <= 10]
    k = float(ok["K"].min()) if len(ok) else float(t["K"].max())
    return k, t


# ---------------------------------------------------------------- план
def build_plan(D: dict, grid_pred: pd.Series, oof_log: np.ndarray, ly: np.ndarray, fold: np.ndarray,
               rule_log: pd.Series, pen: pd.Series, rev, sub) -> None:
    keys, out, skus, val, sales, ship, sidx = (D[k] for k in ("keys", "out", "skus", "val", "sales", "ship", "sidx"))
    reps = pd.read_csv(D["data"] / "reps.csv", encoding="utf-8-sig")
    sk = skus.set_index("sku_id")
    o = out.set_index("outlet_id")
    # скидка: медиана сумма/(штуки·прайс) по истории пары, иначе по точке, иначе 0,965
    sr = sales.assign(pr=sales["price_ratio"].clip(0.85, 1.0))
    disc_pair = sr.groupby(["outlet_id", "sku_id"])["pr"].median()
    disc_out = sr.groupby("outlet_id")["pr"].median()

    # ---- распределение ошибки и проверка на val (всё OOF)
    vg = val["sku_id"].map(sk["group"]).to_numpy()
    resid = ly - oof_log
    v = val.assign(y=val["units_per_month"], group=vg, rep_id=val["outlet_id"].map(o["rep_id"]),
                   pack=val["sku_id"].map(sk["min_pack"]).astype(float),
                   uprice=val["sku_id"].map(sk["price_kzt"]),
                   pred_med=np.expm1(oof_log).clip(0))
    v["starter"] = starter_pred(ship, out, val)
    sims = []
    for trim in (0.0, 0.05, 0.10):
        ey, pf, ev = np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v))
        for k in range(5):
            te = fold == k
            pools = pools_by_group(resid[~te], vg[~te], trim)
            ey[te], pf[te], ev[te] = value_stats(oof_log[te], vg[te], v["pack"].to_numpy()[te],
                                                 v["uprice"].to_numpy()[te], pools)
        vt = v.assign(ey=ey, pf=pf, ev=ev)
        st = simulate_s3(vt).assign(trim=trim)
        sims.append(st if trim == 0.0 else st[st["правило"].str.startswith("EV")])
        if trim == TRIM:
            v["ey"], v["pf"], v["ev"] = ey, pf, ev
    fail = 2 * v["y"] < v["pack"]
    calib = v.assign(bin=pd.cut(v["pf"], [-0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]), fail=fail).groupby(
        "bin", observed=True).agg(n=("fail", "size"), P_прогноз=("pf", "mean"), доля_провалов=("fail", "mean"))
    mean_chk = pd.DataFrame({"медиана: прогноз/факт": v.groupby("group")["pred_med"].sum() / v.groupby("group")["y"].sum(),
                             "E[y]: прогноз/факт": v.groupby("group")["ey"].sum() / v.groupby("group")["y"].sum()})
    mean_chk.loc["всего"] = [v["pred_med"].sum() / v["y"].sum(), v["ey"].sum() / v["y"].sum()]
    sim = pd.concat(sims, ignore_index=True)
    flagged_b = v["pf"] >= P_FAIL_DNS
    dnsb_false = float((~fail[flagged_b]).mean()) if flagged_b.any() else 0.0
    calib.to_csv(rev / "plan_pfail_calibration.csv")
    mean_chk.to_csv(rev / "plan_mean_check.csv")
    sim.to_csv(rev / "plan_s3_simulation.csv", index=False)
    print("\n-- калибровка P(2y < партии) на val (OOF)\n" + calib.round(3).to_string())
    print("\n-- среднее вместо медианы: прогноз/факт\n" + mean_chk.round(3).to_string())
    print("\n-- симуляция S3 на val-парах (топ-15 на ТП, OOF)\n" + sim.round(1).assign(trim=sim["trim"]).to_string())
    print(f"do_not_sell (b) на val: P≥{P_FAIL_DNS} у {int(flagged_b.sum())} пар, "
          f"из них всё же продали партию {100 * dnsb_false:.1f}%")

    # ---- do_not_sell (a): ритм
    k_best, tune = tune_rhythm(sales)
    tune.to_csv(rev / "plan_dns_rhythm_check.csv", index=False)
    print(f"\n-- без движения: проверка ритма (срез 31.08, повтор в сен–ноя), выбран K={k_best:g}\n" + tune.round(1).to_string())
    rf = rhythm_flags(sales, HIST_END, k_best)
    kk = keys.merge(rf[["outlet_id", "sku_id", "flag", "silence", "normal_gap", "last_units"]], on=["outlet_id", "sku_id"])
    kk["rep_id"] = kk["outlet_id"].map(o["rep_id"])
    kk["price"] = kk["sku_id"].map(sk["price_kzt"])
    kk["w_kg"] = kk["sku_id"].map(sk["weight_kg"])
    kk["disc"] = 1.0  # организаторы проверяют amount_kzt = units × цена (без скидки)
    # следующий месяц: темп × сезонный уровень последнего месяца (ноябрь) — «как берут сейчас».
    # индекс декабря 2025 не берём: за один год праздник и тренд стоящих пар не разделить
    nov = sidx.loc[pd.Period("2026-11", "M")]
    kk["units"] = (kk["rate"] * kk["group"].map(nov)).clip(lower=0)

    cur = kk[~kk["flag"]].copy()
    cur["action"] = "current"
    cur["reason"] = [f"берёт ~{u:.0f} шт/мес, заказ раз в {g:.0f} дн." if u >= 1 else
                     f"берёт ~{u:.1f} шт/мес, заказ раз в {g:.0f} дн."
                     for u, g in zip(cur["units"], cur["normal_gap"])]
    dna = kk[kk["flag"]].copy()
    dna["action"] = "do_not_sell"
    dna["reason"] = [f"без повтора {s / 7:.0f} нед. при обычном интервале {g / 7:.0f} нед."
                     if g >= 7 else f"без повтора {s / 7:.0f} нед. при обычном интервале {g:.0f} дн."
                     for s, g in zip(dna["silence"], dna["normal_gap"])]
    dna["stock_kzt"] = dna["last_units"] * dna["price"] * dna["disc"]

    # ---- кандидаты на new: вся сетка, товар ни разу не отгружали, пары нет в val
    shipped = pd.MultiIndex.from_frame(ship[["outlet_id", "sku_id"]].drop_duplicates())
    vidx = pd.MultiIndex.from_frame(val[["outlet_id", "sku_id"]])
    c = grid_pred.rename("m").reset_index()
    ci = pd.MultiIndex.from_frame(c[["outlet_id", "sku_id"]])
    c = c[~ci.isin(shipped) & ~ci.isin(vidx)].reset_index(drop=True)
    ci = pd.MultiIndex.from_frame(c[["outlet_id", "sku_id"]])
    c["group"] = c["sku_id"].map(sk["group"])
    c["pack"] = c["sku_id"].map(sk["min_pack"]).astype(float)
    c["price"] = c["sku_id"].map(sk["price_kzt"])
    c["w_kg"] = c["sku_id"].map(sk["weight_kg"])
    c["disc"] = 1.0
    c["rep_id"] = c["outlet_id"].map(o["rep_id"])
    c["rule_u"] = np.expm1(rule_log.reindex(ci).to_numpy())
    c["pen"] = pen.reindex(ci).to_numpy()
    pools = pools_by_group(resid, vg, TRIM)
    c["ey"], c["pf"], c["ev"] = value_stats(c["m"].to_numpy(), c["group"].to_numpy(), c["pack"].to_numpy(),
                                            (c["price"] * c["disc"]).to_numpy(), pools)
    c["is_ka"] = c["outlet_id"].map(o["is_key_account"]).fillna(0).astype(int) == 1
    pos = c[c["ev"] > 0].sort_values("ev", ascending=False)
    pos = pos[~pos["is_ka"] | (pos.groupby(["rep_id", "is_ka"]).cumcount() < MAX_KA_NEW)]
    new = pos.groupby("rep_id").head(MAX_NEW).copy()
    new["action"] = "new"
    new["units"] = new["ey"]
    typ = o["type"].to_dict(); loc = o["locality"].to_dict()
    new["reason"] = [f"похожие точки ({typ[oid]}, {loc[oid]}) продают ~{r:.0f} шт/мес; здесь ждём ~{md:.0f} "
                     f"(в среднем {u:.0f}), риск не продать партию {100 * p:.0f}%"
                     for oid, r, md, u, p in zip(new["outlet_id"], new["rule_u"], np.expm1(new["m"]), new["ey"], new["pf"])]
    # do_not_sell (b): «не ставить» — часто стоит у похожих, но здесь партия не уйдёт
    rest = c[(c["pf"] >= P_FAIL_DNS) & ~pd.MultiIndex.from_frame(c[["outlet_id", "sku_id"]]).isin(
        pd.MultiIndex.from_frame(new[["outlet_id", "sku_id"]]))]
    dnb = rest.sort_values(["pen", "pf"], ascending=False).groupby("rep_id").head(DNS_B_PER_REP).copy()
    dnb["action"] = "do_not_sell"
    dnb["units"] = dnb["ey"]
    dnb["reason"] = [f"ставить не стоит: ждём ~{u:.1f} шт/мес, партия {pk:.0f} шт не уйдёт за 2 мес. "
                     f"(риск {100 * p:.0f}%), хотя у {100 * pe:.0f}% похожих стоит"
                     for u, pk, p, pe in zip(dnb["ey"], dnb["pack"], dnb["pf"], dnb["pen"])]

    cols = ["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]
    parts = []
    for d in (cur, new, dna, dnb):
        d = d.copy()
        d["units"] = d["units"].round(1)
        d["amount_kzt"] = (d["units"] * d["price"]).round(0)  # = units × цена, как проверяют организаторы
        d["kg"] = (d["units"] * d["w_kg"]).round(3)
        parts.append(d)
    plan = pd.concat([p[cols] for p in parts], ignore_index=True)
    plan = plan.sort_values(["rep_id", "action", "amount_kzt"], ascending=[True, True, False]).reset_index(drop=True)
    # проверки правил new
    nw = plan[plan["action"] == "new"]
    assert nw.groupby("rep_id").size().max() <= MAX_NEW
    assert (nw["outlet_id"].map(o["is_key_account"]) == 1).groupby(nw["rep_id"]).sum().max() <= MAX_KA_NEW
    assert (nw["outlet_id"].map(o["rep_id"]) == nw["rep_id"]).all()
    nwi = pd.MultiIndex.from_frame(nw[["outlet_id", "sku_id"]])
    assert not nwi.isin(shipped).any() and not nwi.isin(vidx).any()
    assert not plan.duplicated(["outlet_id", "sku_id", "action"]).any()
    plan.to_csv(sub / "plan.csv", index=False)
    cnt = plan["action"].value_counts().to_dict()
    print(f"\nplan.csv: {len(plan)} строк {cnt}; new: {len(nw)} на {nw['rep_id'].nunique()} ТП, "
          f"ожидаемо {new['units'].sum():.0f} шт/мес, {nw['amount_kzt'].sum() / 1e6:.2f} млн ₸/мес, "
          f"EV S3 {new['ev'].sum() / 1e6:.2f} млн ₸; do_not_sell: без движения {len(dna)}, не ставить {len(dnb)}")
    print("new по группам:", new["group"].value_counts().to_dict())

    # ---- сводка супервайзера
    rn = reps.set_index("rep_id")["rep_name"].to_dict()
    sv = reps.set_index("rep_id")["supervisor_id"].to_dict()
    pl = plan.assign(sv=plan["rep_id"].map(sv))
    new_s = new.assign(sv=new["rep_id"].map(sv), amount=new["units"] * new["price"] * new["disc"])
    dna_s = dna.assign(sv=dna["rep_id"].map(sv))
    rows = []
    for s_id, d in pl.groupby("sv"):
        cu, nn = d[d["action"] == "current"], new_s[new_s["sv"] == s_id]
        da = dna_s[dna_s["sv"] == s_id]
        top_new = nn.sort_values("ev", ascending=False).head(3)
        top_risk = da.sort_values("stock_kzt", ascending=False).head(3)
        rows.append({
            "supervisor_id": s_id, "ТП": d["rep_id"].nunique(),
            "current шт/мес": round(cu["units"].sum()), "current ₸/мес": round(cu["amount_kzt"].sum()),
            "new постановок": len(nn), "new шт/мес": round(nn["units"].sum()), "new ₸/мес": round(nn["amount"].sum()),
            "new EV S3 ₸": round(nn["ev"].sum()),
            "без движения": len(da), "без движения: партии на полке ₸": round(da["stock_kzt"].sum()),
            "не ставить": int(((d["action"] == "do_not_sell")).sum() - len(da)),
            "главные постановки": "; ".join(
                f"{rn[r.rep_id]}: {sk.loc[r.sku_id, 'name']} → {r.outlet_id}, ~{r.units:.0f} шт/мес, "
                f"{r.units * r.price * r.disc / 1e3:.0f} тыс ₸" for r in top_new.itertuples()),
            "главные риски": "; ".join(
                f"{rn[r.rep_id]}: {sk.loc[r.sku_id, 'name']} в {r.outlet_id} без повтора {r.silence / 7:.0f} нед., "
                f"на полке ~{r.stock_kzt / 1e3:.0f} тыс ₸" for r in top_risk.itertuples()),
        })
    sup = pd.DataFrame(rows)
    sup.to_csv(sub / "supervisor_summary.csv", index=False)
    print("\n-- сводка супервайзеров\n" + sup.drop(columns=["главные постановки", "главные риски"]).to_string())
