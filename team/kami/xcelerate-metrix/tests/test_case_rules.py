import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import test_features
from metrix.plan_rules import existing_item_status, empirical_pack_risk, weak_pack
from metrix.case_validation import predict_category_centers, audit_outputs_match

class CaseRuleProperties(unittest.TestCase):
    def test_pack_boundary_is_inclusive_for_viability(self):
        self.assertEqual(weak_pack(np.array([4.99,5.,5.01]),10).tolist(),[True,False,False])
        np.testing.assert_allclose(empirical_pack_risk([5.],[10.],[0.,0.]),[0.])
        np.testing.assert_allclose(empirical_pack_risk([0.],[10.],[0.,0.]),[1.])

    def test_pause_rule_does_not_read_future(self):
        f=test_features.FeatureProperties();f.setUp()
        past=f.shipments.copy()
        old=existing_item_status(past,'2026-11-29')
        future=past.iloc[:1].copy();future['date']='2026-12-30';future['units']=999999
        pd.testing.assert_frame_equal(old,existing_item_status(pd.concat([past,future],ignore_index=True),'2026-11-29'))
        self.assertEqual(old.loc[('O1','S1'),'days_without_order'],28)
        self.assertEqual(old.loc[('O1','S1'),'action'],'current')

    def test_pause_threshold_is_strict_and_uses_the_observed_rhythm(self):
        ship=pd.DataFrame({'outlet_id':['A','A','B','B'],'sku_id':['S']*4,'date':['2026-07-01','2026-07-22','2026-06-22','2026-07-01'],'units':[1]*4,'doc_type':['отгрузка']*4})
        out=existing_item_status(ship,'2026-09-30')
        self.assertEqual(out.loc[('A','S'),'days_without_order'],70)
        self.assertEqual(out.loc[('A','S'),'action'],'current')
        self.assertEqual(out.loc[('B','S'),'action'],'do_not_sell')
        self.assertEqual(out.loc[('B','S'),'units'],0)

    def test_category_prediction_ignores_held_labels_and_handles_empty_ka(self):
        train=pd.DataFrame({'outlet_id':['A','B','C','D'],'sku_id':['S']*4,'prediction':[1.,2.,8.,9.],'actual':[2.,3.,7.,10.],'is_key_account':[0]*4})
        held=pd.DataFrame({'outlet_id':['E','F'],'sku_id':['S']*2,'prediction':[2.,8.],'actual':[0.,999.],'is_key_account':[0,1]})
        expected=predict_category_centers(train,held,3)
        held['actual']=[100000.,-100000.]
        pd.testing.assert_frame_equal(expected,predict_category_centers(train,held,3))
        self.assertEqual(expected.loc[1,'category'],'KA')
        self.assertEqual(expected.loc[1,'category_prediction'],5.)
        self.assertEqual(expected.loc[1,'center_support'],0)

    def test_audit_cache_rejects_changed_sources_and_corrupt_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);file=root/'test.csv';file.write_text('unchanged')
            summary={'input_fingerprint':'v1','output_sha256':{'test.csv':hashlib.sha256(file.read_bytes()).hexdigest()}}
            self.assertTrue(audit_outputs_match(root,summary,'v1'))
            self.assertFalse(audit_outputs_match(root,summary,'v2'))
            file.write_text('changed')
            self.assertFalse(audit_outputs_match(root,summary,'v1'))

if __name__=='__main__':unittest.main()
