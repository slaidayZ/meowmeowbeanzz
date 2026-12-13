"""Small numpy learners (sklearn is blocked on the team machine by Windows policy).

- LADRidge: median (L1) regression with ridge penalty via IRLS; fits log1p(y).
- Logistic: L2-regularised logistic regression via Newton steps.
- GBM: gradient boosting of shallow trees on L1 loss (median leaves), histogram splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Design:
    """Numeric + one-hot columns, standardised with train statistics."""

    def __init__(self, numeric: list[str], categorical: list[str]):
        self.numeric, self.categorical = numeric, categorical

    def fit(self, df: pd.DataFrame) -> "Design":
        x = df[self.numeric].to_numpy(float)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in self.categorical}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = [(df[self.numeric].to_numpy(float) - self.mu) / self.sd]
        for c in self.categorical:
            v = df[c].astype(str).to_numpy()
            parts.append(np.stack([(v == lv).astype(float) for lv in self.levels[c]], 1))
        x = np.hstack(parts)
        return np.hstack([np.ones((len(df), 1)), x])

    def names(self) -> list[str]:
        return ["intercept"] + self.numeric + [f"{c}={lv}" for c in self.categorical for lv in self.levels[c]]


class LADRidge:
    def __init__(self, alpha: float = 1.0, iters: int = 60):
        self.alpha, self.iters = alpha, iters

    def fit(self, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> "LADRidge":
        n, p = x.shape
        w0 = np.ones(n) if w is None else w
        pen = np.full(p, self.alpha)
        pen[0] = 0.0
        beta = np.linalg.solve(x.T @ (x * w0[:, None]) + np.diag(pen), x.T @ (w0 * y))
        for _ in range(self.iters):
            r = np.abs(y - x @ beta)
            ww = w0 / np.maximum(r, 1e-3)
            beta = np.linalg.solve(x.T @ (x * ww[:, None]) + np.diag(pen) * ww.mean(), x.T @ (ww * y))
        self.beta = beta
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.beta


class Logistic:
    def __init__(self, alpha: float = 1.0, iters: int = 50):
        self.alpha, self.iters = alpha, iters

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Logistic":
        p = x.shape[1]
        beta = np.zeros(p)
        pen = np.full(p, self.alpha)
        pen[0] = 0.0
        for _ in range(self.iters):
            pr = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
            g = x.T @ (pr - y) + pen * beta
            h = x.T @ (x * (pr * (1 - pr))[:, None]) + np.diag(pen + 1e-6)
            step = np.linalg.solve(h, g)
            beta -= step
            if np.abs(step).max() < 1e-7:
                break
        self.beta = beta
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(x @ self.beta, -30, 30)))


class GBM:
    """L1 gradient boosting with depth-limited trees on quantile-binned features."""

    def __init__(self, n_trees=300, lr=0.05, depth=3, min_leaf=20, bins=32, subsample=0.8, colsample=0.8, seed=0):
        self.n_trees, self.lr, self.depth, self.min_leaf = n_trees, lr, depth, min_leaf
        self.bins, self.subsample, self.colsample, self.seed = bins, subsample, colsample, seed

    def _bin(self, x):
        return np.stack([np.searchsorted(self.edges[j], x[:, j], side="right") for j in range(x.shape[1])], 1).astype(np.int16)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GBM":
        rng = np.random.default_rng(self.seed)
        self.edges = [np.unique(np.quantile(x[:, j], np.linspace(0, 1, self.bins + 1)[1:-1])) for j in range(x.shape[1])]
        xb = self._bin(x)
        self.f0 = float(np.median(y))
        f = np.full(len(y), self.f0)
        self.trees = []
        n, p = xb.shape
        for _ in range(self.n_trees):
            rows = rng.random(n) < self.subsample
            cols = np.flatnonzero(rng.random(p) < self.colsample)
            if len(cols) == 0:
                cols = np.arange(p)
            g = np.sign(y - f)  # negative gradient of L1
            tree = self._grow(xb, g, y - f, rows, cols)
            self.trees.append(tree)
            f += self.lr * self._apply(tree, xb)
        return self

    def _grow(self, xb, g, resid, rows, cols):
        nodes = [(np.flatnonzero(rows), 0, 0)]  # (idx, depth, node_id)
        tree = {}
        nid = 1
        while nodes:
            idx, d, node = nodes.pop()
            best = None
            if d < self.depth and len(idx) >= 2 * self.min_leaf:
                gi = g[idx]
                base = gi.sum() ** 2 / len(idx)
                for j in cols:
                    b = xb[idx, j]
                    cnt = np.bincount(b, minlength=self.bins + 1)
                    sm = np.bincount(b, weights=gi, minlength=self.bins + 1)
                    cl, sl = np.cumsum(cnt)[:-1], np.cumsum(sm)[:-1]
                    cr, sr = len(idx) - cl, gi.sum() - sl
                    ok = (cl >= self.min_leaf) & (cr >= self.min_leaf)
                    if not ok.any():
                        continue
                    gain = np.where(ok, sl ** 2 / np.maximum(cl, 1) + sr ** 2 / np.maximum(cr, 1) - base, -np.inf)
                    t = int(np.argmax(gain))
                    if best is None or gain[t] > best[0]:
                        best = (gain[t], j, t)
            if best is None or best[0] <= 1e-9:
                tree[node] = ("leaf", float(np.median(resid[idx])))
                continue
            _, j, t = best
            left, right = nid, nid + 1
            nid += 2
            tree[node] = ("split", j, t, left, right)
            m = xb[idx, j] <= t
            nodes.append((idx[m], d + 1, left))
            nodes.append((idx[~m], d + 1, right))
        return tree

    def _apply(self, tree, xb):
        out = np.zeros(len(xb))
        stack = [(0, np.arange(len(xb)))]
        while stack:
            node, idx = stack.pop()
            t = tree[node]
            if t[0] == "leaf":
                out[idx] = t[1]
            else:
                m = xb[idx, t[1]] <= t[2]
                stack.append((t[3], idx[m]))
                stack.append((t[4], idx[~m]))
        return out

    def predict(self, x: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        return self.staged(x, [n_trees or len(self.trees)])[0]

    def staged(self, x: np.ndarray, stops: list[int]) -> list[np.ndarray]:
        """Predictions after each number of trees in `stops` (one pass)."""
        xb = self._bin(x)
        f = np.full(len(xb), self.f0)
        out, want = [], sorted(set(stops))
        for i, tr in enumerate(self.trees, 1):
            f += self.lr * self._apply(tr, xb)
            if i in want:
                out.append(f.copy())
        return [out[want.index(s)] for s in stops]

    def importance(self) -> np.ndarray:
        imp = np.zeros(len(self.edges))
        for tr in self.trees:
            for t in tr.values():
                if t[0] == "split":
                    imp[t[1]] += 1
        return imp / max(imp.sum(), 1)
