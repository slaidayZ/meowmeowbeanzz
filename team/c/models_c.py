"""В · модели похожести. Все учатся только на истории (стоящие пары), прогноз в ln(1+штук).

rule      медиана ln(1+q) стоящих пар по товар × сегмент × locality (с откатом)
additive  ln(1+q) = μ[товар, сегмент] + b[точка]       — «масштаб точки» из её профиля
mf        additive + U[точка]·V[товар] (ALS на остатках) — дозаполнение матрицы точка × товар
knn       additive + взвешенный остаток товара у k похожих точек (по профилю остатков и долям групп)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42


def rule_pred(keys: pd.DataFrame, out: pd.DataFrame, pairs: pd.DataFrame, min_n: int = 5) -> np.ndarray:
    seg = out.set_index("outlet_id")[["seg", "locality"]]
    k = keys.join(seg, on="outlet_id")
    p = pairs.join(seg, on="outlet_id")
    res = pd.Series(np.nan, index=p.index)
    for by in (["sku_id", "seg", "locality"], ["sku_id", "seg"], ["sku_id"]):
        g = k.groupby(by)["y_hist"].agg(["median", "size"])
        g = g[g["size"] >= min_n]["median"]
        m = p.join(g.rename("m"), on=by)["m"]
        res = res.fillna(m)
    return res.fillna(k["y_hist"].median()).to_numpy()


class Additive:
    """y[o,s] = mu[s, seg(o)] + b[o]; mu сжимается к mu[s], b — к 0 (ridge), веса = месяцы наблюдения."""

    def __init__(self, lam_b: float = 3.0, lam_mu: float = 20.0, n_iter: int = 15, eb: bool = False):
        self.lam_b, self.lam_mu, self.n_iter, self.eb = lam_b, lam_mu, n_iter, eb

    def fit(self, keys: pd.DataFrame, out: pd.DataFrame):
        self.outlets = out["outlet_id"].to_numpy()
        self.o_ix = {o: i for i, o in enumerate(self.outlets)}
        self.skus = np.sort(keys["sku_id"].unique())
        self.s_ix = {s: i for i, s in enumerate(self.skus)}
        segs = out["seg"].to_numpy()
        self.seg_names = np.unique(segs)
        seg_ix = {s: i for i, s in enumerate(self.seg_names)}
        self.o_seg = np.array([seg_ix[s] for s in segs])
        oi = keys["outlet_id"].map(self.o_ix).to_numpy()
        si = keys["sku_id"].map(self.s_ix).to_numpy()
        y = keys["y_hist"].to_numpy(float)
        w = np.sqrt(keys["w"].to_numpy(float))
        gi = self.o_seg[oi]
        nO, nS, nG = len(self.outlets), len(self.skus), len(self.seg_names)
        lam_mu = np.full(nG, float(self.lam_mu))
        lam_b = np.full(nO, float(self.lam_b))
        for rnd in range(2 if self.eb else 1):
            b = np.zeros(nO)
            for _ in range(self.n_iter):
                r = y - b[oi]
                ms = np.bincount(si, w * r, nS) / np.bincount(si, w, nS)
                num = np.zeros((nS, nG)); den = np.zeros((nS, nG))
                np.add.at(num, (si, gi), w * r); np.add.at(den, (si, gi), w)
                mu = (num + lam_mu[None, :] * ms[:, None]) / (den + lam_mu[None, :])
                r = y - mu[si, gi]
                b = np.bincount(oi, w * r, nO) / (np.bincount(oi, w, nO) + lam_b)
            if self.eb and rnd == 0:
                # эмпирический Байес: λ = σ²/τ² — для μ[товар, сегмент] отдельно по сегменту (сети, АЗС, …),
                # для масштаба точки b — отдельно для новых/старых точек и сетей
                res = y - mu[si, gi] - b[oi]
                s2 = float((w * res ** 2).sum() / w.sum())
                raw = num / np.where(den > 0, den, np.nan) - ms[:, None]
                for g in range(nG):
                    ok = den[:, g] > 0
                    t2 = np.nanvar(raw[ok, g]) - np.mean(s2 / den[ok, g])
                    lam_mu[g] = float(np.clip(s2 / max(t2, 1e-3), 0.5, 200))
                wb = np.bincount(oi, w, nO)
                rb = np.bincount(oi, w * (y - mu[si, gi]), nO) / np.where(wb > 0, wb, np.nan)
                grp_b = getattr(self, "outlet_groups", np.zeros(nO, int))
                for g in np.unique(grp_b):
                    ok = (grp_b == g) & (wb > 0)
                    t2 = np.nanvar(rb[ok]) - np.mean(s2 / wb[ok])
                    lam_b[grp_b == g] = float(np.clip(s2 / max(t2, 1e-3), 0.1, 100))
                self.lam_mu_eb, self.lam_b_eb = lam_mu.copy(), lam_b.copy()
        self.mu, self.b = mu, b
        self.n_obs = np.bincount(oi, minlength=nO)
        self.oi, self.si, self.y, self.wt = oi, si, y, w
        self.resid = y - mu[si, gi] - b[oi]
        return self

    def index(self, pairs: pd.DataFrame):
        return pairs["outlet_id"].map(self.o_ix).to_numpy(), pairs["sku_id"].map(self.s_ix).to_numpy()

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        oi, si = self.index(pairs)
        return self.mu[si, self.o_seg[oi]] + self.b[oi]

    def base(self, pairs: pd.DataFrame) -> np.ndarray:
        oi, si = self.index(pairs)
        return self.mu[si, self.o_seg[oi]]


class MF:
    """ALS ранга k на остатках аддитивной модели по наблюдённым клеткам (неявные нули не вводим)."""

    def __init__(self, add: Additive, rank: int = 4, lam: float = 5.0, n_iter: int = 15):
        self.add, self.rank, self.lam, self.n_iter = add, rank, lam, n_iter

    def fit(self):
        a = self.add
        rng = np.random.default_rng(SEED)
        nO, nS, k = len(a.outlets), len(a.skus), self.rank
        U = 0.01 * rng.standard_normal((nO, k)); V = 0.1 * rng.standard_normal((nS, k))
        oi, si, r, w = a.oi, a.si, a.resid, a.wt
        by_o = pd.Series(np.arange(len(oi))).groupby(oi).indices
        by_s = pd.Series(np.arange(len(si))).groupby(si).indices
        I = np.eye(k)
        for _ in range(self.n_iter):
            for o, ix in by_o.items():
                Vx = V[si[ix]] * w[ix, None]
                U[o] = np.linalg.solve(Vx.T @ V[si[ix]] + self.lam * I, Vx.T @ r[ix])
            for s, ix in by_s.items():
                Ux = U[oi[ix]] * w[ix, None]
                V[s] = np.linalg.solve(Ux.T @ U[oi[ix]] + self.lam * I, Ux.T @ r[ix])
        self.U, self.V = U, V
        return self

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        oi, si = self.add.index(pairs)
        return self.add.predict(pairs) + (self.U[oi] * self.V[si]).sum(1)


def item_knn(add: Additive, pairs: pd.DataFrame, topk: int = 5, min_common: int = 30) -> np.ndarray:
    """Item-kNN: остатки самой точки по 5 товарам, которые больше всего «ходят вместе» с s
    (корреляция остатков по точкам, где стоят оба). Пример: яйцо с игрушкой ~ детские драже/резинка."""
    nO, nS = len(add.outlets), len(add.skus)
    R = np.full((nO, nS), np.nan)
    R[add.oi, add.si] = add.resid
    C = pd.DataFrame(R).corr(min_periods=min_common).fillna(0).to_numpy()
    np.fill_diagonal(C, 0)
    oi, si = add.index(pairs)
    M = ~np.isnan(R)
    Cm = C[si] * M[oi]                                   # похожесть только к товарам, что стоят в точке
    top = np.argpartition(-Cm, topk - 1, axis=1)[:, :topk]
    w = np.clip(np.take_along_axis(Cm, top, 1), 0, None)
    r = np.nan_to_num(R[oi[:, None], top])
    return (w * r).sum(1) / (w.sum(1) + 0.3)


def outlet_profile(add: Additive, out: pd.DataFrame) -> np.ndarray:
    """Вектор точки для поиска похожих: остатки по 40 товарам (0, если товара нет) + доли групп."""
    nO, nS = len(add.outlets), len(add.skus)
    R = np.zeros((nO, nS))
    R[add.oi, add.si] = add.resid
    sh = out.set_index("outlet_id").loc[add.outlets, [c for c in out.columns if c.startswith("sh_")]].fillna(0).to_numpy()
    X = np.hstack([R, 2.0 * (sh - sh.mean(0))])
    return X


class KNN:
    """Остаток товара s у k самых похожих точек того же сегмента, где s стоит (косинус по профилю).
    Прогноз = additive + взвешенный средний остаток соседей (сжатый к 0)."""

    def __init__(self, add: Additive, out: pd.DataFrame, ks=(30, 100), shrink: float = 0.5):
        self.add, self.ks, self.shrink = add, tuple(ks), shrink
        X = outlet_profile(add, out)
        n = np.linalg.norm(X, axis=1, keepdims=True)
        self.Xn = X / np.where(n == 0, 1, n)
        nO, nS = len(add.outlets), len(add.skus)
        self.R = np.full((nO, nS), np.nan)
        self.R[add.oi, add.si] = add.resid

    def predict(self, pairs: pd.DataFrame) -> dict:
        a = self.add
        oi, si = a.index(pairs)
        kmax = max(self.ks)
        res = {f"knn{k}": np.zeros(len(oi)) for k in self.ks}
        res["sim"] = np.zeros(len(oi))
        has = ~np.isnan(self.R)
        for s in np.unique(si):
            for g in np.unique(a.o_seg[oi[si == s]]):
                q = np.where((si == s) & (a.o_seg[oi] == g))[0]
                cand = np.where(has[:, s] & (a.o_seg == g))[0]
                if len(cand) < kmax:
                    cand = np.where(has[:, s])[0]
                S = self.Xn[oi[q]] @ self.Xn[cand].T              # [запрос, кандидат]
                S[oi[q][:, None] == cand[None, :]] = -np.inf      # саму точку не берём
                kk = min(kmax, len(cand) - 1)
                top = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
                St = np.take_along_axis(S, top, 1)
                order = np.argsort(-St, axis=1)
                top = np.take_along_axis(top, order, 1); St = np.take_along_axis(St, order, 1)
                Rt = self.R[cand[top], s]
                for k in self.ks:
                    w = np.clip(St[:, :k], 0, None)
                    res[f"knn{k}"][q] = (w * Rt[:, :k]).sum(1) / (w.sum(1) + self.shrink)
                res["sim"][q] = St[:, : self.ks[0]].mean(1)
        return res


OUTLET_COLS = ["log_qtot", "log_kzt", "n_sku", "log_area", "checkouts_imp", "order_gap", "orders_per_month",
               "active_share", "hist_months"]


def pair_features(keys: pd.DataFrame, out: pd.DataFrame, skus: pd.DataFrame, pairs: pd.DataFrame,
                  mf_cfg=((2, 5.0), (4, 5.0), (8, 20.0)), knn_ks=(30, 100), eb: bool = False) -> pd.DataFrame:
    """Признаки пары (точка, товар) — только из истории отгрузок (ответы val не используются)."""
    p = pairs[["outlet_id", "sku_id"]].reset_index(drop=True)
    info = p.merge(skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id", how="left").merge(
        out, on="outlet_id", how="left")
    add = Additive(lam_b=3, eb=eb)
    if eb:  # группы точек для своего τ² масштаба: сеть / новая / прочие
        add.outlet_groups = np.where(out["is_key_account"].to_numpy() == 1, 2,
                                     np.where(out["is_new_outlet"].to_numpy(), 1, 0))
    add.fit(keys, out)
    oi, si = add.index(p)
    F = pd.DataFrame(index=p.index)
    F["mu"] = add.base(p)
    F["b"] = add.b[oi]
    F["nobs"] = np.log1p(add.n_obs[oi])
    F["rule"] = rule_pred(keys, out, p)
    kg = keys.assign(res=add.resid)
    gr = kg.groupby(["outlet_id", "group"])["res"].agg(["sum", "size"])
    gk = pd.MultiIndex.from_arrays([info["outlet_id"], info["group"]])
    F["gres"] = (gr["sum"] / (gr["size"] + 2)).reindex(gk).fillna(0).to_numpy()
    F["gn"] = gr["size"].reindex(gk).fillna(0).to_numpy()
    # «без движения» (одна партия без повтора): у точки в этой группе и у товара в сегменте
    kd = keys.merge(out[["outlet_id", "seg"]], on="outlet_id")
    dg = kd.groupby(["outlet_id", "group"])["dead"].agg(["sum", "size"])
    F["g_dead"] = ((dg["sum"] + 0.2) / (dg["size"] + 1)).reindex(gk).fillna(0.2).to_numpy()
    sk = pd.MultiIndex.from_arrays([info["sku_id"], info["seg"]])
    ds = kd.groupby(["sku_id", "seg"])["dead"].mean()
    F["s_dead"] = ds.reindex(sk).fillna(ds.mean()).to_numpy()
    pen = kd.groupby(["sku_id", "seg"]).size() / kd["seg"].map(out.groupby("seg").size()).groupby([kd["sku_id"], kd["seg"]]).first()
    F["pen"] = pen.reindex(sk).fillna(0).to_numpy()
    base_add = add.predict(p)
    F["add"] = base_add
    for r, lam in mf_cfg:
        F[f"uv{r}"] = MF(add, rank=r, lam=lam).fit().predict(p) - base_add
    for k, v in KNN(add, out, ks=knn_ks).predict(p).items():
        F[k] = v
    F["item5"] = item_knn(add, p)
    for c in OUTLET_COLS + [c for c in out.columns if c.startswith("sh_")]:
        F[c] = info[c].to_numpy(dtype=float)
    F["new"] = info["is_new_outlet"].astype(int).to_numpy()
    F["ka"] = info["is_key_account"].to_numpy()
    F["lprice"] = np.log(info["price_kzt"].to_numpy())
    F["lpack"] = np.log(info["min_pack"].to_numpy())
    for g in sorted(skus["group"].unique()):
        F["g_" + g[:5]] = (info["group"] == g).astype(int).to_numpy()
    for s_ in sorted(out["seg"].unique()):
        F["t_" + s_[:6]] = (info["seg"] == s_).astype(int).to_numpy()
    for l in sorted(out["locality"].unique()):
        F["l_" + l] = (info["locality"] == l).astype(int).to_numpy()
    F = F.fillna(F.median(numeric_only=True))
    F.index = pd.MultiIndex.from_frame(p)
    return F


# ---------------------------------------------------------------- корма: какие корма точка уже берёт
FEED_ANIMAL = {"S34": "cat", "S35": "cat", "S38": "cat", "S39": "cat", "S40": "cat", "S36": "dog", "S37": "dog"}
FEED_FORM = {"S34": "wet", "S36": "wet", "S39": "wet", "S35": "dry", "S37": "dry", "S38": "other", "S40": "other"}
PREMIUM = {"S14", "S18", "S39"}


def feed_features(keys: pd.DataFrame, out: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Для пар с кормом: темп кормов того же животного / той же формы у точки, остаток ближайшего
    корма (то же животное и форма > то же животное > любой корм), доля кормов; для премиум-товаров —
    склонность точки к премиуму (средний остаток по стоящим премиум-позициям). Прочим парам — 0."""
    add = Additive(lam_b=3).fit(keys, out)
    k = keys.assign(res=add.resid)
    k = k[k["sku_id"].isin(FEED_ANIMAL)].assign(animal=lambda d: d["sku_id"].map(FEED_ANIMAL),
                                                 form=lambda d: d["sku_id"].map(FEED_FORM))
    p = pairs[["outlet_id", "sku_id"]].reset_index(drop=True)
    is_feed = p["sku_id"].isin(FEED_ANIMAL).to_numpy()
    an, fo = p["sku_id"].map(FEED_ANIMAL), p["sku_id"].map(FEED_FORM)
    A = k.groupby(["outlet_id", "animal"]).agg(lq=("q", "sum"), n=("q", "size"), r=("res", "mean"))
    AF = k.groupby(["outlet_id", "animal", "form"])["res"].mean()
    ANY = k.groupby("outlet_id").agg(lq=("q", "sum"), r=("res", "mean"), n=("q", "size"))
    ia = pd.MultiIndex.from_arrays([p["outlet_id"], an])
    other = an.map({"cat": "dog", "dog": "cat"})
    io = pd.MultiIndex.from_arrays([p["outlet_id"], other])
    iaf = pd.MultiIndex.from_arrays([p["outlet_id"], an, fo])
    F = pd.DataFrame(index=p.index)
    F["f_same_lq"] = np.log1p(A["lq"].reindex(ia).fillna(0).to_numpy())
    F["f_other_lq"] = np.log1p(A["lq"].reindex(io).fillna(0).to_numpy())
    F["f_same_n"] = A["n"].reindex(ia).fillna(0).to_numpy()
    r_af, r_a, r_any = AF.reindex(iaf).to_numpy(), A["r"].reindex(ia).to_numpy(), \
        ANY["r"].reindex(p["outlet_id"]).to_numpy()
    F["f_near_res"] = np.where(~np.isnan(r_af), r_af, np.where(~np.isnan(r_a), r_a, np.nan_to_num(r_any)))
    F["f_near_lvl"] = np.where(~np.isnan(r_af), 3, np.where(~np.isnan(r_a), 2, np.where(~np.isnan(r_any), 1, 0)))
    F["f_any_n"] = ANY["n"].reindex(p["outlet_id"]).fillna(0).to_numpy()
    F["f_dog"] = (an == "dog").astype(int).to_numpy()
    for c in F.columns:
        F[c] = np.where(is_feed, F[c], 0)
    kp = keys.assign(res=add.resid)
    prem = kp[kp["sku_id"].isin(PREMIUM)].groupby("outlet_id")["res"].agg(["sum", "size"])
    aff = (prem["sum"] / (prem["size"] + 1)).reindex(p["outlet_id"]).fillna(0).to_numpy()
    F["prem_aff"] = np.where(p["sku_id"].isin(PREMIUM), aff, 0)
    F["is_prem"] = p["sku_id"].isin(PREMIUM).astype(int).to_numpy()
    F.index = pd.MultiIndex.from_frame(p)
    return F


# ---------------------------------------------------------------- 1. структурная формула
class Formula:
    """Аддитивная модель в ln(1+q) по стоящим парам. Члены: товар, точка и «сродства» уровень × группа."""

    def __init__(self, terms=("type", "locality", "district"), lam_s=3.0, lam_a=20.0, n_iter=25):
        self.terms, self.lam_s, self.lam_a, self.n_iter = tuple(terms), lam_s, lam_a, n_iter

    def _codes(self, out_rows: pd.DataFrame, grp: np.ndarray):
        return {t: (out_rows[t].astype(str).to_numpy(), grp) for t in self.terms}

    def fit(self, keys: pd.DataFrame, out: pd.DataFrame):
        o = out.set_index("outlet_id")
        self.o = o
        kr = o.loc[keys["outlet_id"]]
        y = keys["y_hist"].to_numpy(float)
        w = np.sqrt(keys["w"].to_numpy(float))
        sku = keys["sku_id"].to_numpy()
        grp = keys["group"].to_numpy()
        outl = keys["outlet_id"].to_numpy()
        lv = {t: pd.Series(kr[t].astype(str).to_numpy() + "|" + grp) for t in self.terms}
        codes = {t: pd.factorize(lv[t])[0] for t in self.terms}
        names = {t: pd.factorize(lv[t])[1] for t in self.terms}
        sc, sn = pd.factorize(sku)
        oc, on = pd.factorize(outl)
        eff = {t: np.zeros(len(names[t])) for t in self.terms}
        mu, s = np.zeros(len(sn)), np.zeros(len(on))
        def part(excl):
            tot = mu[sc] + s[oc]
            for t in self.terms:
                tot = tot + eff[t][codes[t]]
            return tot - excl
        for _ in range(self.n_iter):
            r = y - part(mu[sc]); mu = np.bincount(sc, w * r) / np.bincount(sc, w)
            for t in self.terms:
                r = y - part(eff[t][codes[t]])
                eff[t] = np.bincount(codes[t], w * r) / (np.bincount(codes[t], w) + self.lam_a)
            r = y - part(s[oc]); s = np.bincount(oc, w * r) / (np.bincount(oc, w) + self.lam_s)
        self.mu = pd.Series(mu, index=sn)
        self.s = pd.Series(s, index=on)
        self.eff = {t: pd.Series(eff[t], index=names[t]) for t in self.terms}
        self.n = {t: pd.Series(np.bincount(codes[t]), index=names[t]) for t in self.terms}
        self.resid = y - part(0)
        return self

    def parts(self, pairs: pd.DataFrame, grp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(структура без точки, масштаб точки s) для пар."""
        rows = self.o.loc[pairs["outlet_id"]]
        base = pairs["sku_id"].map(self.mu).to_numpy()
        for t in self.terms:
            key = rows[t].astype(str).to_numpy() + "|" + grp
            base = base + pd.Series(key).map(self.eff[t]).fillna(0).to_numpy()
        return base, pairs["outlet_id"].map(self.s).fillna(0).to_numpy()


def calib_oof(base, s, ly, grp, fold, betas=np.round(np.arange(0, 1.01, 0.05), 2)):
    """Сдвиг по группе + наклон β к масштабу точки, β выбирается на обучающих частях (по ошибке×)."""
    res, chosen = np.zeros(len(ly)), []
    for k in range(5):
        tr, te = fold != k, fold == k
        best = None
        for b in betas:
            p = base + b * s
            sh = pd.Series(ly[tr] - p[tr]).groupby(grp[tr]).median()
            e = np.mean(np.abs(p[tr] + pd.Series(grp[tr]).map(sh).to_numpy() - ly[tr]))
            if best is None or e < best[0]:
                best = (e, b, sh)
        _, b, sh = best
        chosen.append(b)
        res[te] = base[te] + b * s[te] + pd.Series(grp[te]).map(sh).fillna(sh.median()).to_numpy()
    return res, chosen


def calib_fit(base, s, ly, grp, betas=np.round(np.arange(0, 1.01, 0.05), 2)):
    best = None
    for b in betas:
        p = base + b * s
        sh = pd.Series(ly - p).groupby(grp).median()
        e = np.mean(np.abs(p + pd.Series(grp).map(sh).to_numpy() - ly))
        if best is None or e < best[0]:
            best = (e, b, sh)
    return best[1], best[2]
