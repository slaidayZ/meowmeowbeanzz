"""Leakage, sparse history and reproducibility properties of added features."""
import unittest
import numpy as np
import pandas as pd
import test_features
from metrix.domain_features import build_domain_features, leave_one_out_median
from metrix.collaborative import build_collaborative_features


class DomainProperties(unittest.TestCase):
    def setUp(self):
        fixture = test_features.FeatureProperties()
        fixture.setUp()
        self.outlets, self.skus, self.shipments = fixture.outlets, fixture.skus.copy(), fixture.shipments
        self.skus['name'] = ['Вода 0,5 л', 'Сок 0,5 л', 'Чипсы 100 г']
        self.pairs = self.outlets[['outlet_id']].merge(self.skus[['sku_id']], how='cross')

    def domain(self, shipments=None):
        return build_domain_features(self.outlets, self.skus, self.shipments if shipments is None else shipments, self.pairs, '2026-11-29')

    def cf(self, shipments=None, pairs=None):
        chosen = self.pairs if pairs is None else pairs
        return build_collaborative_features(self.outlets, self.skus,
            self.shipments if shipments is None else shipments, chosen, np.ones(len(chosen)), '2026-11-29')

    def test_exact_leave_one_out_medians_with_ties_and_singleton(self):
        for values in [[7], [1, 2], [1, 1, 3], [1, 2, 3, 9], [0, 1, 3, 4, 8]]:
            frame = pd.DataFrame({'group': ['a']*len(values), 'v': values})
            actual = leave_one_out_median(frame, ['group'], 'v')
            expected = [np.median(values[:i]+values[i+1:]) if len(values)>1 else np.nan for i in range(len(values))]
            np.testing.assert_allclose(actual, expected, equal_nan=True)

    def test_domain_focal_pair_invariance(self):
        mask = self.shipments.outlet_id.eq('O1') & self.shipments.sku_id.eq('S1')
        changed = self.shipments.copy()
        changed.loc[mask, ['units', 'amount_kzt']] *= 1000
        for version in [changed, self.shipments[~mask]]:
            expected = self.domain().query("outlet_id == 'O1' and sku_id == 'S1'").reset_index(drop=True)
            actual = self.domain(version).query("outlet_id == 'O1' and sku_id == 'S1'").reset_index(drop=True)
            pd.testing.assert_frame_equal(expected, actual, check_dtype=False)

    def test_cf_determinism_cold_start_and_pair_order(self):
        expected = self.cf()
        pd.testing.assert_frame_equal(expected, self.cf())
        self.assertTrue(np.isfinite(expected.select_dtypes('number')).all().all())
        self.assertTrue(expected[expected.outlet_id.eq('O3')].collaborative_affinity.eq(0).all())
        self.assertTrue(expected[expected.outlet_id.eq('O3')].collaborative_history_items.eq(0).all())
        actual = self.cf(pairs=self.pairs.iloc[::-1]).sort_values(['outlet_id','sku_id']).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected.sort_values(['outlet_id','sku_id']).reset_index(drop=True), actual)

    def test_future_documents_rejected(self):
        changed = self.shipments.copy()
        changed.loc[0, 'date'] = '2026-12-01'
        for fn in [self.domain, self.cf]:
            with self.assertRaises(ValueError): fn(changed)

    def test_labels_cannot_enter_added_features(self):
        changed = self.shipments.copy()
        changed['units_per_month'] = np.arange(len(changed))*10000
        pd.testing.assert_frame_equal(self.domain(), self.domain(changed))
        pd.testing.assert_frame_equal(self.cf(), self.cf(changed))

    def test_empty_history(self):
        domain = self.domain(self.shipments.iloc[:0])
        self.assertTrue(domain.peer_money_log_reference.eq(0).all())
        self.assertTrue(self.cf(self.shipments.iloc[:0]).collaborative_affinity.eq(0).all())

if __name__ == '__main__': unittest.main()
