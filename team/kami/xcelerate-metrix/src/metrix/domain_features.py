"""Исторические предпочтения подгрупп и робастные ориентиры, без ответов val."""

import warnings
import numpy as np
import pandas as pd


def describe_product(row):
    name = row["name"].lower()
    group = row["group"]
    animal = "cat" if "кош" in name else "dog" if "собак" in name else "none"
    form = next((tag for word, tag in [("сухой", "dry"), ("влажный", "wet"),
                                     ("лакомство", "treat"), ("наполнитель", "litter"),
                                     ("премиум", "premium")] if word in name), "other")
    family = group
    for word, tag in [("энергетик", "energy"), ("кола", "cola"), ("сок", "juice"), ("чай", "tea"),
                      ("вода", "water"), ("жевательная", "gum"), ("батончик", "bar"), ("драже", "candy"),
                      ("яйцо", "egg"), ("мятные", "mint"), ("чипсы", "chips"), ("сухарики", "rusk"),
                      ("орешки", "nuts"), ("семечки", "seeds"), ("крекер", "cracker"), ("попкорн", "popcorn"),
                      ("молочный", "milk"), ("тёмный", "dark"), ("белый", "white"), ("набор", "gift")]:
        if word in name:
            family = group + ":" + tag
            break
    if group == "Корма для животных":
        family = group + ":" + animal + ":" + form
    return pd.Series({"product_family": family, "product_animal": animal,
                      "product_form": form, "product_premium": int("премиум" in name)})


def leave_one_out_median(frame, keys, value):
    result = np.full(len(frame), np.nan)
    for positions in frame.groupby(keys, sort=False).indices.values():
        order = positions[np.argsort(frame.iloc[positions][value].to_numpy(), kind="stable")]
        values = frame.iloc[order][value].to_numpy()
        n = len(values)
        if n < 2:
            continue
        k = n // 2
        if n % 2 == 0:
            result[order[:k]] = values[k]
            result[order[k:]] = values[k - 1]
        else:
            result[order[:k]] = (values[k] + values[k + 1]) / 2
            result[order[k]] = (values[k - 1] + values[k + 1]) / 2
            result[order[k + 1:]] = (values[k - 1] + values[k]) / 2
    return result


def build_domain_features(outlets, skus, shipments, pairs, history_end):
    end = pd.Timestamp(history_end)
    products = skus.merge(skus.apply(describe_product, axis=1), left_index=True, right_index=True)
    base = pairs[["outlet_id", "sku_id"]].merge(outlets[["outlet_id", "type"]], on="outlet_id", validate="many_to_one")
    base = base.merge(products, on="sku_id", validate="many_to_one")
    ship = shipments.copy()
    ship["date"] = pd.to_datetime(ship.date)
    if ship.date.gt(end).any():
        raise ValueError("Будущие документы недопустимы в признаках.")
    sale = ship.doc_type.eq("отгрузка") & ship.units.gt(0)
    ship["trusted_net"] = np.where(sale & ~ship.quantity_price_flag, ship.units, np.where(ship.units < 0, ship.units, 0))
    stats = ship.groupby(["outlet_id", "sku_id"], as_index=False).agg(
        net_amount=("amount_kzt", "sum"), trusted_net=("trusted_net", "sum"))
    first = ship.loc[sale].groupby(["outlet_id", "sku_id"], as_index=False).agg(first=("date", "min"), n=("units", "size"))
    stats = stats.merge(first, on=["outlet_id", "sku_id"], validate="one_to_one")
    stats = stats[stats.n >= 2].merge(products, on="sku_id", validate="many_to_one").merge(outlets[["outlet_id", "type"]], on="outlet_id", validate="many_to_one").reset_index(drop=True)
    days = (end - stats["first"]).dt.days + 1
    stats["money_rate"] = stats.net_amount.clip(lower=0) / stats.price_kzt * 30 / days
    stats["quantity_rate"] = stats.trusted_net.clip(lower=0) * 30 / days
    stats["log_rate"] = np.log1p(stats.money_rate)
    stats["log_quantity"] = np.log1p(stats.quantity_rate)
    out = base[["outlet_id", "sku_id", "product_family", "product_animal", "product_form", "product_premium", "weight_kg"]].copy()
    out["price_per_kg"] = base.price_kzt / base.weight_kg
    out["min_pack_value"] = base.price_kzt * base.min_pack
    key_index = pd.MultiIndex.from_frame(base[["outlet_id", "sku_id"]])
    for suffix, keys in [("sku", ["sku_id"]), ("type", ["sku_id", "type"])]:
        median = stats.groupby(keys).log_rate.median()
        idx = pd.Index(base.sku_id) if len(keys) == 1 else pd.MultiIndex.from_frame(base[keys])
        center = pd.Series(median.reindex(idx).to_numpy())
        stats["loo"] = leave_one_out_median(stats, keys, "log_rate")
        own = stats.set_index(["outlet_id", "sku_id"])
        own_present = key_index.isin(own.index)
        own_loo = own.loo.reindex(key_index).to_numpy()
        center.loc[own_present] = own_loo[own_present]
        out[f"peer_money_log_median_{suffix}"] = center
    out["peer_money_log_reference"] = out.peer_money_log_median_type.fillna(out.peer_money_log_median_sku).fillna(0)

    stats["center"] = stats.groupby(["sku_id", "type"]).log_rate.transform("median")
    stats["affinity"] = stats.log_rate - stats.center
    stats["quantity_affinity"] = stats.log_quantity - stats.groupby(["sku_id", "type"]).log_quantity.transform("median")
    outlet_order = pd.Index(outlets.outlet_id)
    sku_order = pd.Index(products.sku_id)
    matrices = {key: stats.pivot(index="outlet_id", columns="sku_id", values=key).reindex(index=outlet_order, columns=sku_order).to_numpy()
                for key in ["affinity", "quantity_affinity", "money_rate"]}
    for col in ["group_affinity_median", "group_affinity_mean", "group_affinity_spread", "point_affinity_median",
                "animal_affinity_median", "form_affinity_median", "family_affinity_median", "group_quantity_affinity_median",
                "group_money_rate_median", "group_profile_support", "animal_profile_support", "family_profile_support"]:
        out[col] = np.nan
    for sku_pos, sku in products.set_index("sku_id").iterrows():
        positions = np.flatnonzero(base.sku_id.to_numpy() == sku_pos)
        outlet_positions = outlet_order.get_indexer(base.iloc[positions].outlet_id)
        masks = {"group": products["group"].eq(sku["group"]).to_numpy(),
                 "point": np.ones(len(products), dtype=bool),
                 "animal": ((products.product_animal == sku.product_animal) & (products["group"] == sku["group"])).to_numpy(),
                 "form": ((products.product_form == sku.product_form) & (products["group"] == sku["group"])).to_numpy(),
                 "family": products.product_family.eq(sku.product_family).to_numpy()}
        for label, mask in masks.items():
            mask[sku_order.get_loc(sku_pos)] = False
            values = matrices["affinity"][:, mask][outlet_positions]
            support = np.isfinite(values).sum(axis=1)
            if values.shape[1]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(values, axis=1)
                    if label == "group":
                        out.loc[positions, "group_affinity_mean"] = np.nanmean(values, axis=1)
                        out.loc[positions, "group_affinity_spread"] = np.nanstd(values, axis=1)
                        out.loc[positions, "group_quantity_affinity_median"] = np.nanmedian(matrices["quantity_affinity"][:, mask][outlet_positions], axis=1)
                        out.loc[positions, "group_money_rate_median"] = np.nanmedian(matrices["money_rate"][:, mask][outlet_positions], axis=1)
            else:
                med = np.full(len(positions), np.nan)
            out.loc[positions, f"{label}_affinity_median"] = med
            if label in ["group", "animal", "family"]:
                out.loc[positions, f"{label}_profile_support"] = support
    out["group_reference_log_prediction"] = out.peer_money_log_reference + out.group_affinity_median.fillna(out.point_affinity_median).fillna(0)
    return out
