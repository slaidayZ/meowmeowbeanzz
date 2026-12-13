"""Стартовый прогноз организаторов; улучшенные модели добавляются отдельно."""

import pandas as pd


class StarterBaseline:
    """Медиана SKU по типу точки, ключевые клиенты отдельно.

    Точно повторяет ячейки 7, 9 и 11 starter.ipynb. Расширенная очистка здесь
    намеренно не применяется: этот результат нужен как исходное сравнение.
    Ответы val_pairs при обучении этого метода не используются.
    """

    def fit(self, shipments: pd.DataFrame, outlets: pd.DataFrame, history_end: str):
        ship = shipments.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"])
        sales = ship[(ship["doc_type"] == "отгрузка") & (ship["units"] > 0)]
        grouped = sales.groupby(["outlet_id", "sku_id"])
        stats = grouped.agg(first=("date", "min"), last=("date", "max"), n_ship=("units", "size"))
        stats["units"] = ship.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(stats.index).clip(lower=0)
        first = pd.to_datetime(stats["first"])
        end = pd.Timestamp(history_end)
        months = (end.year - first.dt.year) * 12 + end.month - first.dt.month + 1
        stats["q"] = stats["units"] / months.clip(lower=1)
        self.pair_stats = stats.reset_index()
        self.categories = outlets[["outlet_id", "type", "is_key_account"]].copy()
        self.categories["category"] = self.categories["type"].where(
            self.categories["is_key_account"] != 1, "KA")
        stocked = self.pair_stats[self.pair_stats["n_ship"] >= 2]
        self.rates = (stocked.merge(self.categories[["outlet_id", "category"]],
                                   on="outlet_id", validate="many_to_one")
                      .groupby(["sku_id", "category"])["q"].median()
                      .rename("rate").reset_index())
        self.sku_medians = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()
        self.fit_info = {
            "input_shipment_rows": int(len(shipments)),
            "deduplicated_shipment_rows": int(len(ship)),
            "removed_duplicate_rows": int(len(shipments) - len(ship)),
            "historical_positive_pairs": int(len(self.pair_stats)),
            "pairs_with_at_least_two_shipments": int(len(stocked)),
        }
        return self

    def predict(self, pairs: pd.DataFrame):
        frame = pairs[["outlet_id", "sku_id"]].copy()
        frame["_order"] = range(len(frame))
        frame = (frame.merge(self.categories[["outlet_id", "category"]], on="outlet_id",
                             how="left", validate="many_to_one")
                 .merge(self.rates, on=["sku_id", "category"], how="left", validate="many_to_one")
                 .merge(self.sku_medians, on="sku_id", how="left", validate="many_to_one")
                 .sort_values("_order"))
        return frame["rate"].fillna(frame["sku_median"]).fillna(0).to_numpy()
