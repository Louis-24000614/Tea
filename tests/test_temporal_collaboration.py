import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('portable_temporal_eval',ROOT/'tools/evaluate_temporal.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from liquid.system.estimators import KalmanEstimator

class CollaborationTests(unittest.TestCase):
    def test_missing_ground_truth_does_not_invent_metrics(self):
        result=module.evaluate([dict(frame_id=0,timestamp_ns=0,level_proxy=.2)])
        self.assertIsNone(result['models']['kalman']['mae_proxy']);self.assertIsNone(result['volume_calibration'])
    def test_partner_factory_uses_same_inputs(self):
        result=module.evaluate([dict(frame_id=i,timestamp_ns=i*50000000,level_proxy=.2+i*.01) for i in range(5)],factory=KalmanEstimator)
        a=result['models']['partner']['states'];b=result['models']['kalman']['states']
        self.assertEqual(a,b)
    def test_demo_cli_cpu_only(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'result.json'
            subprocess.run([sys.executable,str(ROOT/'tools/evaluate_temporal.py'),'--demo','--output',str(output)],check=True,capture_output=True)
            result=json.loads(output.read_text());self.assertFalse(result['physical_control'])
            self.assertEqual(result['models']['ema']['frames'],100)
    def test_timestamp_discontinuity_is_flagged(self):
        result=module.evaluate([dict(frame_id=0,timestamp_ns=100,level_proxy=.2),dict(frame_id=1,timestamp_ns=50,level_proxy=.8)])
        self.assertFalse(result['models']['kalman']['states'][1]['observation_valid'])

if __name__=='__main__':unittest.main()
