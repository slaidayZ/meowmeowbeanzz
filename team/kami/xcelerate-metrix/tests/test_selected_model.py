"""Boundary and invariance checks for routing and historical transfer."""
import unittest
import numpy as np
import pandas as pd
from metrix.best_model import mix_logs,mixture_median
from metrix.item_graph import HistoricalItemGraph,graph_to_dict,graph_from_dict


class SelectedModelProperties(unittest.TestCase):
    def test_pet_branch_ignores_other_group_components(self):
        original=mix_logs(np.array([1.]),np.array([2.]),np.array([3.]),np.array([4.]),np.array([.5]),np.array([.2]),np.array([True]))
        changed=mix_logs(np.array([1.]),np.array([2000.]),np.array([3000.]),np.array([4000.]),np.array([.5]),np.array([.2]),np.array([True]))
        np.testing.assert_array_equal(original,changed)
        self.assertGreaterEqual(original[0],0)

    def test_zero_mixture_median_boundaries(self):
        q=np.array([[1,2,3,4],[1,2,3,4],[1,2,3,4.]])
        prediction=mixture_median(q,np.array([0,.5,.9]))
        np.testing.assert_allclose(prediction,[3,0,0])

    def test_historical_transfer_ignores_focal_item_at_inference(self):
        f=pd.DataFrame([{'outlet_id':f'O{i}','sku_id':sku,'type':'shop','area_m2':20+i,'checkouts':1,'peer_money_log_reference':1.,'item_affinity_A':i/10,'item_affinity_B':-i/10} for i in range(6) for sku in ['A','B']])
        h=f[['outlet_id','sku_id']].copy();h['feature_position']=np.arange(len(f));h['log_target']=1+np.arange(len(f))*.01
        graph=HistoricalItemGraph().fit(f,h,excluded_outlets=['O5']);before=graph.predict(f)
        changed=f.copy()
        for sku in ['A','B']:changed.loc[changed.sku_id.eq(sku),'item_affinity_'+sku]=9999
        pd.testing.assert_frame_equal(before,graph.predict(changed))
        pd.testing.assert_frame_equal(before,graph_from_dict(graph_to_dict(graph)).predict(f))
        self.assertEqual(graph.models['A']['donors'],5)
        modified=h.copy();modified.loc[modified.outlet_id.eq('O5'),'log_target']=9999
        second=HistoricalItemGraph().fit(f,modified,excluded_outlets=['O5'])
        pd.testing.assert_frame_equal(before,second.predict(f))

if __name__=='__main__':unittest.main()
