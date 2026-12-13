"""Проверка исключения целевого SKU, окон, холодного старта и частей по точкам."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrix.features import build_pair_features, make_validation_index


class FeatureProperties(unittest.TestCase):
    def setUp(self):
        self.config = {
            "history_start": "2026-09-01", "history_end": "2026-11-29",
            "features": {"recent_days": 30, "long_window_days": 90,
                         "short_history_days": 90, "rate_period_days": 30},
        }
        self.outlets = pd.DataFrame([
            {"outlet_id": "O1", "type": "АЗС", "district": "D1", "locality": "город", "rep_id": "R1",
             "area_m2": 50., "checkouts": 1., "is_key_account": 0, "opened_at": None},
            {"outlet_id": "O2", "type": "магазин", "district": "D2", "locality": "город", "rep_id": "R2",
             "area_m2": 100., "checkouts": 2., "is_key_account": 0, "opened_at": None},
            {"outlet_id": "O3", "type": "кафе", "district": "D1", "locality": "село", "rep_id": "R1",
             "area_m2": np.nan, "checkouts": np.nan, "is_key_account": 0, "opened_at": "2026-11-25"},
        ])
        self.skus = pd.DataFrame([
            {"sku_id": "S1", "group": "Напитки", "price_kzt": 100, "weight_kg": .5, "min_pack": 12},
            {"sku_id": "S2", "group": "Напитки", "price_kzt": 80, "weight_kg": .5, "min_pack": 12},
            {"sku_id": "S3", "group": "Снеки", "price_kzt": 50, "weight_kg": .1, "min_pack": 6},
        ])
        rows = [
            ("O1", "S1", "2026-10-01", 10, 1000, False),
            ("O1", "S1", "2026-11-01", 20, 2000, False),
            ("O1", "S2", "2026-10-15", 12, 960, False),
            ("O1", "S2", "2026-11-10", 24, 1920, False),
            ("O1", "S2", "2026-11-20", -2, -160, False),
            ("O1", "S3", "2026-10-15", 3, 150, False),
            ("O1", "S3", "2026-11-25", 6, 300, True),
            ("O2", "S1", "2026-11-02", 30, 3000, False),
            ("O2", "S1", "2026-11-10", 30, 3000, False),
        ]
        self.shipments = pd.DataFrame(rows, columns=["outlet_id", "sku_id", "date", "units", "amount_kzt", "quantity_price_flag"])
        self.shipments["doc_type"] = np.where(self.shipments.units > 0, "отгрузка", "возврат")

    def build(self, shipments=None):
        return build_pair_features(self.outlets, self.skus,
                                   self.shipments if shipments is None else shipments, self.config)[0]

    @staticmethod
    def pair(frame, outlet="O1", sku="S1"):
        return frame[(frame.outlet_id == outlet) & (frame.sku_id == sku)].reset_index(drop=True)

    def test_other_sku_totals_frequency_and_returns(self):
        row = self.pair(self.build()).iloc[0]
        self.assertEqual(row.point_other_gross_units_all, 45)
        self.assertEqual(row.point_other_net_units_all, 43)
        self.assertEqual(row.target_group_other_gross_units_all, 36)
        self.assertEqual(row.target_group_other_net_units_all, 34)
        self.assertEqual(row.point_other_n_skus, 2)
        self.assertEqual(row.point_other_n_groups, 2)
        self.assertEqual(row.point_other_order_days, 3)
        self.assertEqual(row.point_other_days_since_last_order, 4)
        self.assertEqual(row.point_other_mean_order_gap_days, 20.5)
        self.assertEqual(row.target_group_other_mean_order_gap_days, 26)
        self.assertEqual(row.point_other_gross_units_recent, 30)
        self.assertEqual(row.point_other_gross_units_previous, 15)
        self.assertAlmostEqual(row.point_other_amount_trend_ratio, 2.)
        self.assertAlmostEqual(row.point_other_flagged_row_share, .25)
        self.assertEqual(row.point_other_trusted_units_all, 39)
        self.assertAlmostEqual(row.sku_peer_mean_units_per_30d, 60 * 30 / 28)

    def test_changes_to_target_pair_cannot_change_its_predictors(self):
        expected = self.pair(self.build())
        mask = (self.shipments.outlet_id == "O1") & (self.shipments.sku_id == "S1")
        removed = self.shipments.loc[~mask].copy()
        altered = self.shipments.copy()
        altered.loc[mask, "units"] *= 1000
        altered.loc[mask, "amount_kzt"] *= 1000
        added = pd.concat([altered, pd.DataFrame([
            {"outlet_id": "O1", "sku_id": "S1", "date": date, "units": 5000,
             "amount_kzt": 500000, "quantity_price_flag": False, "doc_type": "отгрузка"}
            for date in ["2026-09-01", "2026-11-28"]
        ])], ignore_index=True)
        for version in [removed, altered, added]:
            with self.subTest(rows=len(version)):
                pd.testing.assert_frame_equal(expected, self.pair(self.build(version)), check_dtype=False, rtol=1e-10, atol=1e-10)

    def test_cold_start_preserves_unknowns(self):
        row = self.pair(self.build(), "O3").iloc[0]
        self.assertEqual(row.history_exposure_days, 5)
        self.assertEqual(row.exposure_days_recent, 5)
        self.assertEqual(row.exposure_days_previous, 0)
        self.assertEqual(row.other_history_available, 0)
        self.assertEqual(row.area_m2_missing, 1)
        self.assertTrue(pd.isna(row.area_m2))
        for column in ["point_other_mean_order_gap_days", "point_other_days_since_last_order",
                       "point_other_amount_trend_ratio", "profile_g01_amount_share_all",
                       "point_other_gross_units_per_30d_previous"]:
            self.assertTrue(pd.isna(row[column]), column)

    def test_all_empty_history_is_supported(self):
        features = self.build(self.shipments.iloc[:0])
        self.assertEqual(len(features), 9)
        self.assertTrue(features.other_history_available.eq(0).all())
        self.assertTrue(features.point_other_mean_order_gap_days.isna().all())

    def test_day_windows_have_correct_boundaries(self):
        additions = pd.DataFrame([
            {"outlet_id": "O1", "sku_id": "S3", "date": date, "units": 1,
             "amount_kzt": 50, "quantity_price_flag": False, "doc_type": "отгрузка"}
            for date in ["2026-10-30", "2026-10-31"]
        ])
        row = self.pair(self.build(pd.concat([self.shipments, additions], ignore_index=True))).iloc[0]
        self.assertEqual(row.point_other_gross_units_recent, 31)
        self.assertEqual(row.point_other_gross_units_previous, 16)

    def test_future_documents_are_rejected(self):
        altered = self.shipments.copy()
        altered.loc[0, "date"] = "2026-12-01"
        with self.assertRaisesRegex(ValueError, "границах истории"):
            self.build(altered)

    def test_extra_target_column_cannot_enter_features(self):
        with_labels = self.shipments.copy()
        with_labels["units_per_month"] = np.arange(len(with_labels)) * 100000
        pd.testing.assert_frame_equal(self.build(), self.build(with_labels))

    def test_folds_are_deterministic_and_outlets_do_not_overlap(self):
        pairs = pd.DataFrame({"outlet_id": np.repeat([f"O{i}" for i in range(10)], 3),
                              "sku_id": ["S1", "S2", "S3"] * 10})
        first = make_validation_index(pairs, 42, 5)
        pd.testing.assert_frame_equal(first, make_validation_index(pairs, 42, 5))
        self.assertTrue(first.groupby("outlet_id").fold.nunique().eq(1).all())
        self.assertEqual(first.fold.nunique(), 5)


if __name__ == "__main__":
    unittest.main()
