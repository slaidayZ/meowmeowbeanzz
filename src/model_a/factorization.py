"""Outlet × SKU matrix factorisation on shipment history (no val answers).

x[o,s] = log1p(units per active month of the outlet), observed only where the pair shipped.
Model: x[o,s] ≈ mu[format(o), s] + b[o] + u[o]·v[s], ALS with L2 penalty, observed cells only
(an empty cell is unknown, not zero demand). Rank and penalty are chosen on 10% held-out
history cells with a fixed seed, so the choice never sees val answers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
RANKS = (2, 4, 8)
LAMBDAS = (1.0, 5.0, 20.0)


def history_table(F):
    p = F["pair"][["outlet_id", "sku_id", "rate_outlet"]]
    o_idx = {o: i for i, o in enumerate(F["outlets"]["outlet_id"])}
    s_idx = {s: j for j, s in enumerate(F["skus"]["sku_id"])}
    fmt = F["outlets"]["format"].to_numpy()
    f_idx = {f: i for i, f in enumerate(sorted(set(fmt)))}
    return (p["outlet_id"].map(o_idx).to_numpy(), p["sku_id"].map(s_idx).to_numpy(), np.log1p(p["rate_outlet"].to_numpy()),
            o_idx, s_idx, np.array([f_idx[f] for f in fmt]), len(o_idx), len(s_idx), len(f_idx))


def fit_mf(oi, si, x, ofmt, n_o, n_s, n_f, k, lam, iters=15, seed=SEED):
    rng = np.random.default_rng(seed)
    fi = ofmt[oi]
    s_mean = np.bincount(si, x, n_s) / np.maximum(np.bincount(si, minlength=n_s), 1)
    fs = fi * n_s + si
    fs_sum, fs_cnt = np.bincount(fs, x, n_f * n_s), np.bincount(fs, minlength=n_f * n_s)
    mu = ((fs_sum + 10 * np.tile(s_mean, n_f)) / (fs_cnt + 10)).reshape(n_f, n_s)
    r = x - mu[fi, si]
    U = np.hstack([np.zeros((n_o, 1)), 0.1 * rng.standard_normal((n_o, k))])   # [b_o, u_o]
    V = np.hstack([np.ones((n_s, 1)), 0.1 * rng.standard_normal((n_s, k))])    # [1, v_s]
    by_o = [np.flatnonzero(oi == o) for o in range(n_o)]
    by_s = [np.flatnonzero(si == s) for s in range(n_s)]
    reg = lam * np.eye(k + 1)
    for _ in range(iters):
        for o in range(n_o):
            idx = by_o[o]
            if len(idx):
                A = V[si[idx]]
                U[o] = np.linalg.solve(A.T @ A + reg, A.T @ r[idx])
        for s in range(n_s):
            idx = by_s[s]
            A = U[oi[idx], 1:]
            V[s, 1:] = np.linalg.solve(A.T @ A + lam * np.eye(k), A.T @ (r[idx] - U[oi[idx], 0]))
    return mu, U, V


def mf_predict(mu, U, V, ofmt, oi, si):
    return mu[ofmt[oi], si] + U[oi, 0] + np.sum(U[oi, 1:] * V[si, 1:], axis=1)


def choose_mf(F):
    """Pick rank and L2 on 10% held-out history cells (no val answers)."""
    oi, si, x, _, _, ofmt, n_o, n_s, n_f = history_table(F)
    hold = np.random.default_rng(SEED).random(len(x)) < 0.1
    rows = []
    for k in RANKS:
        for lam in LAMBDAS:
            mu, U, V = fit_mf(oi[~hold], si[~hold], x[~hold], ofmt, n_o, n_s, n_f, k, lam)
            rows.append({"rank": k, "lambda": lam,
                         "holdout_MAE_log1p": float(np.mean(np.abs(mf_predict(mu, U, V, ofmt, oi[hold], si[hold]) - x[hold])))})
    t = pd.DataFrame(rows).sort_values("holdout_MAE_log1p").reset_index(drop=True)
    return int(t.loc[0, "rank"]), float(t.loc[0, "lambda"]), t


class HistoryMF:
    def fit(self, F, k, lam):
        oi, si, x, self.o_idx, self.s_idx, self.ofmt, n_o, n_s, n_f = history_table(F)
        self.mu, self.U, self.V = fit_mf(oi, si, x, self.ofmt, n_o, n_s, n_f, k, lam)
        return self

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        qo = pairs["outlet_id"].map(self.o_idx).to_numpy()
        qs = pairs["sku_id"].map(self.s_idx).to_numpy()
        return mf_predict(self.mu, self.U, self.V, self.ofmt, qo, qs)


def mf_feature(F, pairs, k, lam):
    return HistoryMF().fit(F, k, lam).predict(pairs)
