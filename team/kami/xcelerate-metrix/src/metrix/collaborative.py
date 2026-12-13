"""Маскированная факторизация прошлых отгрузок, без ответов новых постановок."""

import numpy as np
import pandas as pd


def build_collaborative_features(outlets, skus, shipments, pairs, reference, history_end, seed=42):
    end = pd.Timestamp(history_end)
    ship = shipments.copy()
    ship["date"] = pd.to_datetime(ship.date)
    if ship.date.gt(end).any():
        raise ValueError("Факторизация не может использовать будущие документы.")
    positive = ship.doc_type.eq("отгрузка") & ship.units.gt(0)
    first = ship.loc[positive].groupby(["outlet_id", "sku_id"], as_index=False).agg(first=("date", "min"), n=("units", "size"))
    history = ship.groupby(["outlet_id", "sku_id"], as_index=False).amount_kzt.sum().merge(first, on=["outlet_id", "sku_id"], validate="one_to_one")
    history = history[history.n >= 2].merge(skus[["sku_id", "price_kzt"]], on="sku_id", validate="many_to_one").merge(outlets[["outlet_id", "type"]], on="outlet_id", validate="many_to_one")
    days = (end - history["first"]).dt.days + 1
    history["z"] = np.log1p(history.amount_kzt.clip(lower=0) / history.price_kzt * 30 / days)
    history["residual"] = history.z - history.groupby(["sku_id", "type"]).z.transform("median")
    matrix = history.pivot(index="outlet_id", columns="sku_id", values="residual").reindex(index=outlets.outlet_id, columns=skus.sku_id)
    observed = matrix.notna().to_numpy()
    values = matrix.fillna(0).to_numpy()  # Zeros here are ignored by the observed mask.
    n, m = values.shape
    rank, ridge = 8, 3.
    identity = np.eye(rank)
    factors = np.random.default_rng(seed).normal(0, .1, (m, rank))
    users = np.zeros((n, rank))
    for _ in range(20):
        a = np.einsum("ij,jk,jl->ikl", observed, factors, factors) + ridge * identity
        b = values @ factors
        users = np.linalg.solve(a, b[..., None])[..., 0]
        a_item = np.einsum("ij,ik,il->jkl", observed, users, users) + ridge * identity
        b_item = values.T @ users
        factors = np.linalg.solve(a_item, b_item[..., None])[..., 0]
    a = np.einsum("ij,jk,jl->ikl", observed, factors, factors) + ridge * identity
    b = values @ factors
    predictions = np.zeros_like(values)
    # Re-encode each outlet without its target SKU; item factors are learned from past only.
    for item in range(m):
        vector = factors[item]
        mask = observed[:, item]
        a_without = a - mask[:, None, None] * np.outer(vector, vector)
        b_without = b - mask[:, None] * values[:, item, None] * vector
        encoded = np.linalg.solve(a_without, b_without[..., None])[..., 0]
        predictions[:, item] = encoded @ vector
    row_positions = pd.Index(outlets.outlet_id).get_indexer(pairs.outlet_id)
    item_positions = pd.Index(skus.sku_id).get_indexer(pairs.sku_id)
    score = predictions[row_positions, item_positions]
    result = pairs[["outlet_id", "sku_id"]].copy()
    result["collaborative_affinity"] = score
    result["collaborative_log_reference"] = reference + score
    result["collaborative_history_items"] = observed.sum(axis=1)[row_positions] - observed[row_positions, item_positions]
    return result
