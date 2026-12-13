"""Repeat the full calculation; require identical deliverables and validate saved model."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from metrix.native_runtime import ensure_native_runtime
ensure_native_runtime()
NAMES = ['forecast.csv', 'categories.csv', 'plan.csv', 'method.md']
def hashes():
    return {name: hashlib.sha256((ROOT/'submission'/name).read_bytes()).hexdigest() for name in NAMES}
before = hashes()
start = time.perf_counter()
subprocess.run([sys.executable, '-u', str(ROOT/'run.py'), '--stage', 'all'], cwd=ROOT, check=True)
elapsed = time.perf_counter()-start
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'), '-v'], cwd=ROOT, check=True)
after = hashes()
assert before == after, 'Deliverables changed during reproducibility check'
assert elapsed < 1800, 'Exceeded case runtime limit'
import numpy as np
import pandas as pd
sys.path.insert(0, str(ROOT/'src'))
from metrix.training import predict_saved_model
features = pd.read_csv(ROOT/'data/features/pair_features.csv.gz')
prediction = predict_saved_model(features, ROOT/'models')
expected = pd.read_csv(ROOT/'reports/models/all_pair_predictions.csv.gz')
assert features[['outlet_id','sku_id']].equals(expected[['outlet_id','sku_id']])
assert np.allclose(prediction, expected.units_per_month, rtol=1e-10, atol=1e-10)
forecast = pd.read_csv(ROOT/'submission/forecast.csv')
categories = pd.read_csv(ROOT/'submission/categories.csv')
plan = pd.read_csv(ROOT/'submission/plan.csv')
assert len(forecast)==4000 and len(categories)==120000
assert not forecast.duplicated(['outlet_id','sku_id']).any()
assert not plan.duplicated(['outlet_id','sku_id']).any()
assert np.isfinite(forecast.units_per_month).all() and forecast.units_per_month.ge(0).all()
new=plan.loc[plan.action.eq('new')]
assert len(new)==450 and new.groupby('rep_id').size().le(15).all()
outlets=pd.read_csv(ROOT/'data/raw/outlets.csv').set_index('outlet_id')
assert plan.rep_id.eq(plan.outlet_id.map(outlets.rep_id)).all()
raw_history=pd.read_csv(ROOT/'data/raw/shipments.csv',usecols=['outlet_id','sku_id'])
validation=pd.read_csv(ROOT/'data/raw/val_pairs.csv',usecols=['outlet_id','sku_id'])
keys=pd.MultiIndex.from_frame(new[['outlet_id','sku_id']])
for excluded in [raw_history,validation]:
    assert not keys.isin(pd.MultiIndex.from_frame(excluded)).any()
summary=json.loads((ROOT/'reports/models/summary.json').read_text())
report={'full_run_seconds':round(elapsed,2),'submission_byte_identical_after_rerun':True,
    'forecast_rows':len(forecast),'category_rows':len(categories),'new_rows':len(new),'all_pairs_scored':len(expected),'eligible_new_pairs_scored':len(pd.read_csv(ROOT/'reports/delivery/all_new_pair_forecasts.csv')),
    'ownership_cap_history_exclusions_checked':True,'saved_model_predictions_match':True,
    'selected_method':summary['selected_method'],'log_mae':summary['metrics'][summary['selected_method']]['log_mae'],
    'unique_property_tests':unittest.defaultTestLoader.discover(str(ROOT/'tests')).countTestCases(),'official_S2_S3_not_available':True,'presentation_not_yet_created':True,
    'submission_sha256':after}
(ROOT/'reports/delivery/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
