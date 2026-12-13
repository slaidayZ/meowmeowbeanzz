"""Признаки новых постановок без ответов val и без истории целевого SKU в точке.

build_pair_features — чистая функция: получает только справочники, документы
прошлого и настройки. Все профили и товарные ориентиры исключают текущую
пару. Идентификатор точки и ТП сохраняются как контекст, не как признаки.
"""

import hashlib
import json

import numpy as np
import pandas as pd


SUM_FIELDS = {
    "gross_units": "штуки положительных отгрузок",
    "net_units": "штуки отгрузок за вычетом возвратов",
    "gross_amount": "сумма положительных отгрузок, тенге",
    "net_amount": "сумма отгрузок за вычетом возвратов, тенге",
    "return_units": "возвращённые штуки, положительное число",
    "shipment_rows": "число строк положительных отгрузок",
    "return_rows": "число строк возвратов",
    "flagged_rows": "число подозрительных строк отгрузок",
    "trusted_units": "штуки отгрузок без диагностического флага",
    "trusted_amount": "тенге отгрузок без диагностического флага",
}


def _lookup(table, base, keys, column):
    index = pd.MultiIndex.from_frame(base[keys]) if len(keys) > 1 else pd.Index(base[keys[0]], name=keys[0])
    return table.set_index(keys)[column].reindex(index).reset_index(drop=True)


def _divide(numerator, denominator):
    """Неизвестная или нулевая база даёт NaN, а не бесконечность или ложный ноль."""
    return numerator / denominator.where(denominator > 0)


def _other_frequency(sales, base, keys, end):
    """Число дат, границы и средний интервал заказов после исключения SKU."""
    days = sales[keys + ["sku_id", "date"]].drop_duplicates()
    day_counts = days.groupby(keys + ["date"], as_index=False).agg(n_skus=("sku_id", "nunique"))
    totals = day_counts.groupby(keys, as_index=False).agg(n_days=("date", "size"))
    single_sku_days = days.merge(day_counts, on=keys + ["date"], validate="many_to_one")
    exclusive = (single_sku_days[single_sku_days["n_skus"] == 1]
                 .groupby(keys + ["sku_id"], as_index=False).agg(n_exclusive_days=("date", "size")))
    n_days = _lookup(totals, base, keys, "n_days").fillna(0) - _lookup(exclusive, base, keys + ["sku_id"], "n_exclusive_days").fillna(0)
    boundaries = days.groupby(keys + ["sku_id"], as_index=False).agg(first=("date", "min"), last=("date", "max"))
    chosen = {}
    for column, ascending in [("first", True), ("last", False)]:
        ordered = boundaries.sort_values(keys + [column, "sku_id"], ascending=[True] * len(keys) + [ascending, True])
        rank = ordered.groupby(keys).cumcount()
        first = ordered.loc[rank == 0]
        second = ordered.loc[rank == 1]
        first_sku = _lookup(first, base, keys, "sku_id")
        first_date = _lookup(first, base, keys, column)
        second_date = _lookup(second, base, keys, column)
        chosen[column] = first_date.where(base["sku_id"] != first_sku, second_date)
    span = (chosen["last"] - chosen["first"]).dt.days
    return {
        "order_days": n_days,
        "days_since_last_order": (end - chosen["last"]).dt.days,
        "days_since_first_order": (end - chosen["first"]).dt.days,
        "mean_order_gap_days": _divide(span, n_days - 1),
    }


def build_pair_features(outlets, skus, shipments, config):
    """Return (all pairs, feature dictionary), with no validation labels as input."""
    settings = config["features"]
    recent = int(settings["recent_days"])
    long_window = int(settings["long_window_days"])
    rate_period = int(settings["rate_period_days"])
    if min(recent, long_window, rate_period, int(settings["short_history_days"])) <= 0:
        raise ValueError("Окна признаков должны быть положительными.")
    if long_window < recent:
        raise ValueError("Длинное окно не может быть короче недавнего.")
    start = pd.Timestamp(config["history_start"])
    end = pd.Timestamp(config["history_end"])
    if start > end:
        raise ValueError("Начало истории позже её конца.")
    for table, key in [(outlets, "outlet_id"), (skus, "sku_id")]:
        if table[key].isna().any() or table[key].duplicated().any():
            raise ValueError(f"Пустой или повторяющийся ключ: {key}")
    ship = shipments.copy()
    ship["date"] = pd.to_datetime(ship["date"], errors="raise")
    if ship["date"].isna().any() or not ship["date"].between(start, end).all():
        raise ValueError("Признаки могут использовать только документы в границах истории.")
    if not ship["outlet_id"].isin(outlets["outlet_id"]).all() or not ship["sku_id"].isin(skus["sku_id"]).all():
        raise ValueError("В документах неизвестные точки или SKU.")
    if ship["quantity_price_flag"].dtype != bool:
        raise ValueError("quantity_price_flag должен быть логическим полем.")
    if not np.isfinite(ship[["units", "amount_kzt"]].to_numpy()).all():
        raise ValueError("В очищенных количествах и суммах есть пропуски или бесконечности.")
    ship = ship.merge(skus[["sku_id", "group"]], on="sku_id", validate="many_to_one")
    is_sale = (ship["doc_type"] == "отгрузка") & (ship["units"] > 0)
    is_return = (ship["doc_type"] == "возврат") & (ship["units"] < 0)
    trusted = is_sale & ~ship["quantity_price_flag"]
    ship["gross_units"] = ship["units"].where(is_sale, 0)
    ship["net_units"] = ship["units"]
    ship["gross_amount"] = ship["amount_kzt"].where(is_sale, 0)
    ship["net_amount"] = ship["amount_kzt"]
    ship["return_units"] = -ship["units"].where(is_return, 0)
    ship["shipment_rows"] = is_sale.astype(int)
    ship["return_rows"] = is_return.astype(int)
    ship["flagged_rows"] = (is_sale & ship["quantity_price_flag"]).astype(int)
    ship["trusted_units"] = ship["units"].where(trusted, 0)
    ship["trusted_amount"] = ship["amount_kzt"].where(trusted, 0)

    base = (pd.MultiIndex.from_product([outlets["outlet_id"], skus["sku_id"]], names=["outlet_id", "sku_id"])
            .to_frame(index=False).merge(outlets, on="outlet_id", validate="many_to_one")
            .merge(skus, on="sku_id", validate="many_to_one"))
    output = {}
    dictionary = []

    def add(name, value, description, role="feature", kind="numeric", source="history", excludes_target=True):
        output[name] = value
        dictionary.append({"name": name, "role": role, "kind": kind, "source": source,
                           "excludes_target_pair_history": excludes_target, "description": description})

    for name in ["outlet_id", "rep_id"]:
        add(name, base[name], "Идентификатор для связи и планирования; не вход модели", "context", "text", "outlets", False)
    for name in ["sku_id", "type", "district", "locality", "group"]:
        add(name, base[name], "Категориальный признак из справочника", kind="categorical", source="catalog", excludes_target=False)
    for name in ["area_m2", "checkouts", "is_key_account", "price_kzt", "weight_kg", "min_pack"]:
        add(name, base[name], "Числовой признак из справочника; пропуск сохраняется", source="catalog", excludes_target=False)
    for name in ["area_m2", "checkouts"]:
        add(f"{name}_missing", base[name].isna().astype(int), f"1, если {name} неизвестно", source="catalog", excludes_target=False)
    opened = pd.to_datetime(base["opened_at"], errors="raise")
    if (opened > end).any():
        raise ValueError("В справочнике есть ещё не открытые на конец истории точки.")
    exposure_start = opened.fillna(start).clip(lower=start)
    exposure_days = (end - exposure_start).dt.days + 1
    add("opening_date_known", opened.notna().astype(int), "Известна дата недавнего открытия", source="outlets", excludes_target=False)
    add("known_outlet_age_days", (end - opened).dt.days, "Возраст точки, только если дата открытия известна", source="outlets", excludes_target=False)
    add("history_exposure_days", exposure_days, "Доступные календарные дни истории с учётом открытия", source="outlets", excludes_target=False)
    add("short_history", (exposure_days < settings["short_history_days"]).astype(int), "Короткая доступная история", source="outlets", excludes_target=False)
    add("min_pack_amount_kzt", base["min_pack"] * base["price_kzt"], "Справочная стоимость минимальной партии", source="skus", excludes_target=False)

    recent_mask = ship["date"] > end - pd.Timedelta(days=recent)
    previous_mask = (ship["date"] > end - pd.Timedelta(days=2 * recent)) & ~recent_mask
    long_mask = ship["date"] > end - pd.Timedelta(days=long_window)
    windows = {"all": (ship, exposure_days),
               "recent": (ship.loc[recent_mask], exposure_days.clip(upper=recent)),
               "previous": (ship.loc[previous_mask], (exposure_days - recent).clip(lower=0, upper=recent)),
               "long": (ship.loc[long_mask], exposure_days.clip(upper=long_window))}
    aggregates = {}
    focal = {}
    point_other = {}
    group_other = {}
    for window, (frame, observed_days) in windows.items():
        add(f"exposure_days_{window}", observed_days, f"Календарных дней доступно в окне {window}", source="calendar", excludes_target=False)
        pair = frame.groupby(["outlet_id", "sku_id"], as_index=False)[list(SUM_FIELDS)].sum()
        aggregates[window] = pair
        pair_with_group = pair.merge(skus[["sku_id", "group"]], on="sku_id", validate="many_to_one")
        point = pair.groupby("outlet_id", as_index=False)[list(SUM_FIELDS)].sum()
        group = pair_with_group.groupby(["outlet_id", "group"], as_index=False)[list(SUM_FIELDS)].sum()
        focal[window] = {}
        point_other[window] = {}
        group_other[window] = {}
        for metric, description in SUM_FIELDS.items():
            own = _lookup(pair, base, ["outlet_id", "sku_id"], metric).fillna(0)
            point_value = _lookup(point, base, ["outlet_id"], metric).fillna(0) - own
            group_value = _lookup(group, base, ["outlet_id", "group"], metric).fillna(0) - own
            focal[window][metric] = own
            point_other[window][metric] = point_value
            group_other[window][metric] = group_value
            add(f"point_other_{metric}_{window}", point_value, f"Другие SKU точки: {description}; окно {window}")
            if metric in ["gross_units", "gross_amount", "net_units", "trusted_units", "shipment_rows"]:
                add(f"target_group_other_{metric}_{window}", group_value, f"Другие SKU группы целевого товара: {description}; окно {window}")
        for prefix, values in [("point_other", point_other[window]), ("target_group_other", group_other[window])]:
            add(f"{prefix}_gross_units_per_{rate_period}d_{window}",
                _divide(values["gross_units"] * rate_period, observed_days),
                f"Отгруженные штуки других SKU на {rate_period} дней экспозиции; {prefix}, окно {window}")

    for prefix, values in [("point_other", point_other), ("target_group_other", group_other)]:
        recent_rate = _divide(values["recent"]["gross_amount"], windows["recent"][1])
        previous_rate = _divide(values["previous"]["gross_amount"], windows["previous"][1])
        add(f"{prefix}_amount_trend_ratio", _divide(recent_rate, previous_rate),
            f"Отношение суммы на день за последние и предыдущие {recent} дней; NaN без положительной базы")
        add(f"{prefix}_no_previous_shipments", (values["previous"]["shipment_rows"] == 0).astype(int),
            "Нет наблюдаемых отгрузок других SKU в предыдущем окне; это не нулевой спрос")
    add("point_other_return_unit_ratio", _divide(point_other["all"]["return_units"], point_other["all"]["gross_units"]), "Возвращённые штуки / отгруженные штуки других SKU")
    add("point_other_flagged_row_share", _divide(point_other["all"]["flagged_rows"], point_other["all"]["shipment_rows"]), "Доля подозрительных строк среди других отгрузок точки")
    add("point_other_trusted_unit_share", _divide(point_other["all"]["trusted_units"], point_other["all"]["gross_units"]), "Доля штук других SKU без диагностического флага")
    add("other_history_available", (point_other["all"]["shipment_rows"] > 0).astype(int), "Есть положительные отгрузки хотя бы одного другого SKU")
    add("target_group_other_history_available", (group_other["all"]["shipment_rows"] > 0).astype(int), "Есть положительные отгрузки других SKU целевой группы")

    sales = ship.loc[is_sale.to_numpy()].copy()
    stocked = sales[["outlet_id", "sku_id", "group"]].drop_duplicates()
    point_counts = stocked.groupby("outlet_id", as_index=False).agg(n_skus=("sku_id", "size"), n_groups=("group", "nunique"))
    group_counts = stocked.groupby(["outlet_id", "group"], as_index=False).agg(n_skus=("sku_id", "size"))
    has_focal = (focal["all"]["shipment_rows"] > 0).astype(int)
    group_n = _lookup(group_counts, base, ["outlet_id", "group"], "n_skus").fillna(0)
    add("point_other_n_skus", _lookup(point_counts, base, ["outlet_id"], "n_skus").fillna(0) - has_focal, "Число других SKU с положительными отгрузками")
    add("target_group_other_n_skus", group_n - has_focal, "Число других SKU целевой группы с положительными отгрузками")
    add("point_other_n_groups", _lookup(point_counts, base, ["outlet_id"], "n_groups").fillna(0) - ((group_n == 1) & (has_focal == 1)).astype(int), "Число групп с отгрузками после исключения целевого SKU")
    for prefix, keys in [("point_other", ["outlet_id"]), ("target_group_other", ["outlet_id", "group"])]:
        for metric, value in _other_frequency(sales, base, keys, end).items():
            add(f"{prefix}_{metric}", value, f"Ритм заказов других SKU: {metric}; {prefix}. Интервал неизвестен при менее двух датах")

    # Fixed group profile, with focal SKU subtracted only from its own group.
    groups = sorted(skus["group"].unique())
    for window in ["all", "long"]:
        pair = aggregates[window].merge(skus[["sku_id", "group"]], on="sku_id", validate="many_to_one")
        grouped = pair.groupby(["outlet_id", "group"], as_index=False)[["gross_amount", "gross_units"]].sum()
        for group_id, group_name in enumerate(groups, 1):
            subset = grouped[grouped["group"] == group_name]
            for metric in ["gross_amount", "gross_units"]:
                value = _lookup(subset, base, ["outlet_id"], metric).fillna(0) - focal[window][metric].where(base["group"] == group_name, 0)
                add(f"profile_g{group_id:02d}_{metric}_{window}", value, f"Профиль: {group_name}, {SUM_FIELDS[metric]}, без целевого SKU; окно {window}")
                if metric == "gross_amount":
                    add(f"profile_g{group_id:02d}_amount_share_{window}", _divide(value, point_other[window]["gross_amount"]), f"Доля группы {group_name} в сумме других отгрузок; окно {window}")

    # Historical SKU priors use OTHER OUTLETS only, not the target pair itself.
    first_sales = sales.groupby(["outlet_id", "sku_id"], as_index=False).agg(first_sale=("date", "min"))
    rates = (aggregates["all"].merge(first_sales, on=["outlet_id", "sku_id"], how="inner", validate="one_to_one")
             .merge(outlets[["outlet_id", "type"]], on="outlet_id", validate="many_to_one"))
    rates = rates.loc[rates["shipment_rows"] >= 2].copy()
    denominator = (end - rates["first_sale"]).dt.days + 1
    rates["rate"] = rates["net_units"].clip(lower=0) * rate_period / denominator
    rates["trusted_rate"] = (rates["trusted_units"] - rates["return_units"]).clip(lower=0) * rate_period / denominator
    for prefix, keys in [("sku_peer", ["sku_id"]), ("sku_type_peer", ["sku_id", "type"])]:
        grouped = rates.groupby(keys, as_index=False).agg(n_outlets=("outlet_id", "size"), sum_rate=("rate", "sum"), sum_trusted_rate=("trusted_rate", "sum"))
        own_rate = _lookup(rates, base, ["outlet_id", "sku_id"], "rate")
        own_trusted = _lookup(rates, base, ["outlet_id", "sku_id"], "trusted_rate")
        n_peers = _lookup(grouped, base, keys, "n_outlets").fillna(0) - own_rate.notna().astype(int)
        add(f"{prefix}_n_outlets", n_peers, "Число других точек с не менее чем двумя отгрузками SKU; исторический, потенциально смещённый ориентир")
        for metric, own, total in [(f"mean_units_per_{rate_period}d", own_rate, "sum_rate"), (f"mean_trusted_units_per_{rate_period}d", own_trusted, "sum_trusted_rate")]:
            add(f"{prefix}_{metric}", _divide(_lookup(grouped, base, keys, total).fillna(0) - own.fillna(0), n_peers), "Средний исторический темп SKU в других точках; не прогноз и не исправление перекоса выбора")

    features = pd.DataFrame(output)
    numeric = features.select_dtypes(include="number")
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("В признаках появились бесконечные значения.")
    if features[["outlet_id", "sku_id"]].duplicated().any() or len(features) != len(outlets) * len(skus):
        raise ValueError("Неполная или повторяющаяся матрица точка × SKU.")
    if {"units_per_month", "actual", "prediction"} & set(features.columns):
        raise ValueError("Ответы или предсказания попали в признаки.")
    return features, dictionary


def make_validation_index(pairs, seed, n_folds):
    outlet_ids = np.sort(pairs["outlet_id"].unique())
    if not 2 <= n_folds <= len(outlet_ids):
        raise ValueError("Недопустимое число частей проверки.")
    np.random.default_rng(seed).shuffle(outlet_ids)
    assignment = {outlet: index % n_folds for index, outlet in enumerate(outlet_ids)}
    result = pairs[["outlet_id", "sku_id"]].copy()
    result["fold"] = result["outlet_id"].map(assignment)
    return result


def run_features(config):
    paths = config["paths"]
    outlets = pd.read_csv(paths["processed_dir"] / "outlets_clean.csv")
    skus = pd.read_csv(paths["data_dir"] / "skus.csv")
    shipments = pd.read_csv(paths["processed_dir"] / "shipments_clean.csv")
    features, dictionary = build_pair_features(outlets, skus, shipments, config)
    from metrix.domain_features import build_domain_features
    from metrix.collaborative import build_collaborative_features
    domain = build_domain_features(outlets, skus, shipments, features, config["history_end"])
    domain = domain.drop(columns=[c for c in domain if c in features and c not in ["outlet_id", "sku_id"]])
    features = features.merge(domain, on=["outlet_id", "sku_id"], validate="one_to_one")
    collaborative = build_collaborative_features(outlets, skus, shipments, features,
                        features.peer_money_log_reference.to_numpy(), config["history_end"], config["seed"])
    features = features.merge(collaborative, on=["outlet_id", "sku_id"], validate="one_to_one")
    from metrix.item_profiles import build_item_profiles
    items = build_item_profiles(outlets, skus, shipments, features, config["history_end"])
    features = features.merge(items, on=["outlet_id", "sku_id"], validate="one_to_one")
    from metrix.history_refinement import build_history_refinement
    from metrix.factor_views import build_factor_views
    from metrix.pet_features import build_pet_features
    extra_tables = []
    for builder in [build_history_refinement, build_factor_views, build_pet_features]:
        extra = builder(outlets, skus, shipments, features[['outlet_id','sku_id']], config['history_end'])
        features = features.merge(extra,on=['outlet_id','sku_id'],validate='one_to_one')
        extra_tables.append(extra)
        print(f'Дополнительный профиль: {builder.__name__}, {len(extra.columns)-2} признаков.',flush=True)
    for table in [domain, collaborative, items, *extra_tables]:
        for c in table:
            if c in ["outlet_id", "sku_id"]:
                continue
            dictionary.append({"name": c, "role": "feature",
                "kind": "categorical" if features[c].dtype == "object" else "numeric",
                "source": "catalog and historical documents only",
                "description": "Product attributes / robust historical peer and other-SKU profile" if table is domain else
                    "Masked ALS on past shipments; focal SKU excluded from outlet encoding; global item factors use past only" if table is collaborative else
                    "History of named other SKU: money/catalog-price log rate or SKU/type centered affinity; focal SKU is NaN"})
    # Explicit usecols prevents loading future outcomes even accidentally.
    validation = pd.read_csv(paths["data_dir"] / "val_pairs.csv", usecols=["outlet_id", "sku_id"])
    test = pd.read_csv(paths["data_dir"] / "test_pairs.csv", usecols=["outlet_id", "sku_id"])
    validation_index = make_validation_index(validation, config["seed"], config["validation_folds"])
    index = features.set_index(["outlet_id", "sku_id"]).index
    for pairs in [validation, test]:
        if pairs.duplicated().any() or not pd.MultiIndex.from_frame(pairs).isin(index).all():
            raise ValueError("Проверочные или тестовые пары не покрыты таблицей признаков.")
    feature_names = [item["name"] for item in dictionary if item["role"] == "feature"]
    categorical = [item["name"] for item in dictionary if item["kind"] == "categorical"]
    output = paths["features_dir"]
    reports = paths["reports_dir"] / "features"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    table_path = output / "pair_features.csv.gz"
    features.to_csv(table_path, index=False, float_format="%.12g", compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
    validation_index.to_csv(output / "validation_index.csv", index=False)
    test.to_csv(output / "test_index.csv", index=False)
    schema = {
        "format": "csv.gz", "table": "pair_features.csv.gz", "keys": ["outlet_id", "sku_id"],
        "context_columns": ["outlet_id", "rep_id"], "feature_columns": feature_names,
        "categorical_columns": categorical, "target": "units_per_month",
        "target_location": "data_dir/val_pairs.csv; join separately for training",
        "history_end": config["history_end"], "settings": config["features"],
        "missing_values": "Keep NaN. No learned imputation or scaling at this stage.",
        "group_mapping": {f"g{index:02d}": group for index, group in enumerate(sorted(skus["group"].unique()), 1)},
        "dictionary": dictionary,
    }
    (output / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(dictionary).to_csv(reports / "feature_dictionary.csv", index=False)
    missing = pd.DataFrame({"feature": feature_names, "missing_rows": features[feature_names].isna().sum().to_numpy()})
    missing["missing_share"] = missing["missing_rows"] / len(features)
    missing.to_csv(reports / "missing_values.csv", index=False, float_format="%.12g")
    fold_sizes = validation_index.groupby("fold").agg(n_pairs=("sku_id", "size"), n_outlets=("outlet_id", "nunique"))
    fold_sizes.to_csv(reports / "validation_folds.csv")
    keys = pd.concat([validation.head(5), test.head(5)]).drop_duplicates()
    example_columns = ["outlet_id", "sku_id", "type", "group", "point_other_n_skus", "point_other_gross_units_all", "target_group_other_gross_units_all", "point_other_days_since_last_order", "point_other_amount_trend_ratio", "point_other_flagged_row_share"]
    keys.merge(features[example_columns], on=["outlet_id", "sku_id"], validate="one_to_one").to_csv(reports / "example_pairs.csv", index=False, float_format="%.12g")
    summary = {
        "rows": len(features), "columns": len(features.columns), "model_features": len(feature_names),
        "categorical_features": len(categorical), "numeric_features": len(feature_names) - len(categorical),
        "validation_pairs": len(validation), "test_pairs": len(test),
        "validation_outlets": int(validation["outlet_id"].nunique()),
        "validation_test_outlet_overlap": len(set(validation["outlet_id"]) & set(test["outlet_id"])),
        "all_target_labels_excluded": True, "focal_sku_excluded_from_history_profiles": True,
        "collaborative_note": "Outlet encoding excludes focal SKU; global item factors use all past shipments, never future labels",
        "history_end": config["history_end"], "random_seed": config["seed"],
        "rows_without_other_sku_history": int((features["other_history_available"] == 0).sum()),
        "table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
    }
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Признаки для прогноза новых постановок", "",
        f"Подготовлено {len(features):,} пар «точка × товар»: {len(feature_names)} признаков модели, включая {len(categorical)} категориальных.",
        "Прогнозы пока не обучались. Эта таблица описывает точки и товары на конец истории.", "",
        "## Что описывают признаки", "",
        "- Тип, район, местность, площадь и кассы точки; SKU, группа, цена, вес и минимальная партия.",
        "- Объёмы, деньги, возвраты и качество документов по другим товарам точки.",
        "- Те же характеристики для других товаров группы целевого SKU.",
        f"- Вся история, последние {config['features']['recent_days']} и {config['features']['long_window_days']} дней, предыдущие {config['features']['recent_days']} дней.",
        "- Объёмы на доступный день истории, чтобы новая точка не выглядела слабой только из-за возраста.",
        "- Разнообразие ассортимента, доли пяти групп, давность и средний интервал заказов.",
        "- Отдельные темпы и относительные предпочтения по каждому другому SKU; собственная история целевого товара скрыта, отсутствие истории остаётся NaN.",
        "- Робастные медианы, товарные подгруппы и скрытые предпочтения по маскированной факторизации прошлых отгрузок.",
        "- Исторические темпы того же SKU в других точках; это ориентир, который может содержать перекос выбора.", "",
        "## Как предотвращается утечка ответа", "",
        "Функция построения получает только справочники и документы до конца истории. Она не принимает ответы val_pairs.",
        "Сам файл val_pairs читается только по outlet_id и sku_id для индекса проверки; units_per_month не загружается.",
        "Для каждой пары из профилей точки и её групп вычтены отгрузки именно этого SKU, включая его влияние на число дат заказов и ассортимент.",
        "В ориентирах SKU по другим точкам исключён вклад текущей точки. outlet_id и rep_id оставлены для связи, но исключены из feature_columns.",
        "В факторизации профиль точки пересчитан без целевого SKU; общие товарные факторы обучены на всей прошлой истории. Ненаблюдаемые покупки не считаются нулевым спросом.",
        "Пять частей проверки разделены по точкам. Одна точка целиком принадлежит одной части; обучение моделей ещё не выполнялось.", "",
        "## Пропуски и нули", "",
        "Неизвестная площадь, кассы, возраст и неопределённые отношения остаются NaN. Средний интервал неизвестен при менее двух датах заказов.",
        "Нулевая сумма отгрузок означает отсутствие наблюдаемых отгрузок в данном срезе, а не доказательство нулевого спроса на новый товар.",
        "При отсутствии предыдущего положительного объёма отношение тренда не вычисляется; рядом есть индикатор отсутствия отгрузок.",
        "Ноябрь заканчивается 29-го числа: динамика рассчитана по равным окнам дней с учётом даты открытия, а не по несопоставимым календарным месяцам.",
        "Для окон с подозрительными количествами доступны и исходные объёмы, и показатели без помеченных строк. Исходные количества не исправлялись.", "",
        "## Использование", "",
        "1. Прочитать `data/features/pair_features.csv.gz` через pandas.read_csv.",
        "2. Использовать только столбцы `feature_columns` из `data/features/schema.json` как вход модели.",
        "3. Отдельно присоединить ответы из val_pairs по двум ключам и fold из validation_index.csv.",
        "4. При каждой проверке обучаться на четырёх частях и предсказывать пятую. Обучаемое заполнение пропусков, отбор признаков и калибровку выполнять только на обучающей части.",
        "5. Для test_index.csv получить прогнозы тем же набором признаков.", "",
        "## Файлы", "",
        "- `data/features/pair_features.csv.gz`: все пары, без ответов.",
        "- `data/features/schema.json`: имена, типы, роли и определения каждого признака.",
        "- `data/features/validation_index.csv`: проверочные пары и номера частей.",
        "- `data/features/test_index.csv`: тестовые пары в исходном порядке.",
        "- В этой папке: `feature_dictionary.csv`, `missing_values.csv`, `validation_folds.csv`, `example_pairs.csv`, `summary.json`.",
    ]
    (reports / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Признаки: {len(features):,} пар, {len(feature_names)} входов модели. Ответы val не использованы.")
    print(f"Таблица: {table_path}")
    print(f"Отчёт: {reports}")
    return 0
