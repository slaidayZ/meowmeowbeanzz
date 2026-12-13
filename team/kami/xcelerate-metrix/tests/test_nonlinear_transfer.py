"""Historical-only source semantics, serialization and focal-profile invariance."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from metrix.nonlinear_transfer import NonlinearItemTransfer,load_nonlinear_source


class NonlinearTransferProperties(unittest.TestCase):
    def fixture(self):
        f=pd.DataFrame([{'outlet_id':f'O{i}','sku_id':sku,'type':'shop','district':'d','locality':'city','area_m2':20+i,'checkouts':1,'history_exposure_days':300,'point_other_n_skus':1,'target_group_other_n_skus':1,'group_affinity_median':i/10,'point_affinity_median':i/10,'peer_money_log_reference':1.,'item_affinity_A':i/10,'item_affinity_B':-i/10,'item_money_log_A':i/5,'item_money_log_B':i/7} for i in range(6) for sku in ['A','B']])
        h=f[['outlet_id','sku_id']].copy();h['feature_position']=np.arange(len(f));h['log_target']=1+np.arange(len(f))*.05
        return f,h

    def test_future_focal_pair_cannot_enter_source(self):
        f,h=self.fixture()
        with self.assertRaises(ValueError):load_nonlinear_source({},f,h,f[['outlet_id','sku_id']].iloc[:1])

    def test_focal_profile_excluded_and_saved_source_reproduces(self):
        f,h=self.fixture();source=NonlinearItemTransfer().fit(f,h);expected=source.predict(f);changed=f.copy()
        for sku in ['A','B']:
            for kind in ['affinity','money_log']:changed.loc[changed.sku_id.eq(sku),f'item_{kind}_{sku}']=10000
        changed['actual']=1e12
        pd.testing.assert_frame_equal(expected,source.predict(changed))
        with tempfile.TemporaryDirectory() as tmp:
            source.save(Path(tmp));pd.testing.assert_frame_equal(expected,NonlinearItemTransfer.load(Path(tmp)).predict(f))

if __name__=='__main__':unittest.main()
