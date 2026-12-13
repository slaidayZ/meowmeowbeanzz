import unittest
import numpy as np
import pandas as pd
import test_features
from metrix.item_profiles import build_item_profiles
from metrix.training import aggregate_log_predictions

class ItemProfileProperties(unittest.TestCase):
    def setUp(self):
        fixture=test_features.FeatureProperties();fixture.setUp()
        self.outlets,self.skus,self.shipments=fixture.outlets,fixture.skus,fixture.shipments
        self.pairs=self.outlets[['outlet_id']].merge(self.skus[['sku_id']],how='cross')
    def build(self,shipments=None):
        return build_item_profiles(self.outlets,self.skus,self.shipments if shipments is None else shipments,self.pairs,'2026-11-29')
    def test_focal_history_excluded_and_other_item_signal_retained(self):
        expected=self.build().query("outlet_id == 'O1' and sku_id == 'S1'").reset_index(drop=True)
        mask=self.shipments.outlet_id.eq('O1')&self.shipments.sku_id.eq('S1')
        altered=self.shipments.copy();altered.loc[mask,['units','amount_kzt']]*=1000
        for version in [altered,self.shipments[~mask]]:
            actual=self.build(version).query("outlet_id == 'O1' and sku_id == 'S1'").reset_index(drop=True)
            pd.testing.assert_frame_equal(expected,actual,check_dtype=False)
        self.assertTrue(expected.item_money_log_S1.isna().all())
        self.assertTrue(expected.item_money_log_S2.gt(0).all())
    def test_empty_and_cold_history_stay_unknown(self):
        self.assertTrue(self.build(self.shipments.iloc[:0]).filter(like='item_').isna().all().all())
        self.assertTrue(self.build().query("outlet_id == 'O3'").filter(like='item_').isna().all().all())
    def test_future_rejected_and_labels_ignored(self):
        changed=self.shipments.copy();changed['units_per_month']=99999
        pd.testing.assert_frame_equal(self.build(),self.build(changed))
        changed.loc[0,'date']='2026-12-01'
        with self.assertRaises(ValueError):self.build(changed)
    def test_ensemble_clips_members_before_log_averaging(self):
        np.testing.assert_allclose(aggregate_log_predictions([[-2.,4.],[2.,0.]]),np.expm1([1.,2.]))

if __name__=='__main__':unittest.main()
