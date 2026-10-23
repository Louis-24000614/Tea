"""Portable normalized-proxy replay; reads CSV only, sends no robot commands."""
import argparse
import csv
import importlib
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from liquid.system.adapters import record_observation,finite
from liquid.system.estimators import SingleFrameEstimator,EMAEstimator,KalmanEstimator
from liquid.system.interfaces import LiquidStateEstimator

def evaluate(records: list[dict], level_column: str='level_proxy',gt_column: str='gt_level_proxy',factory=None) -> dict:
    origin=next((int(r['timestamp_ns']) for r in records if finite(r.get('timestamp_ns')) is not None),None)
    models={'single':SingleFrameEstimator(),'ema':EMAEstimator(),'kalman':KalmanEstimator()}
    if factory:
        custom=factory()
        if not isinstance(custom,LiquidStateEstimator):raise TypeError('custom factory must return LiquidStateEstimator')
        models['partner']=custom
    result={}
    for name,model in models.items():
        model.reset();errors=[];outputs=[]
        for row in records:
            observation=record_observation(row,level_column,'offline_csv',origin,confidence_field='confidence',visibility_field='visibility')
            state=model.update(observation)
            estimate=state.estimated_level;gt=finite(row.get(gt_column))
            if estimate is not None and not math.isfinite(estimate):raise ValueError('estimator returned nonfinite level')
            if gt is not None and estimate is not None:errors.append(abs(estimate-gt))
            outputs.append(dict(frame_id=observation.frame_id,timestamp=state.timestamp,level=estimate,
                level_rate=state.level_rate,uncertainty=state.uncertainty,observation_valid=state.observation_valid,
                estimator_name=state.estimator_name,diagnostic_flags=state.diagnostic_flags))
        result[name]=dict(frames=len(records),observations_valid=sum(o['observation_valid'] for o in outputs),
                          labeled_predictions=len(errors),mae_proxy=float(np.mean(errors)) if errors else None,states=outputs)
    return dict(level_unit='normalized_proxy',volume_calibration=None,physical_control=False,models=result)

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--demo',action='store_true');choice.add_argument('--input',type=Path)
    p.add_argument('--level-column',default='level_proxy');p.add_argument('--gt-column',default='gt_level_proxy')
    p.add_argument('--estimator',help='module:zero_argument_factory');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.demo:
        rng=np.random.default_rng(7)
        records=[dict(frame_id=i,timestamp_ns=i*50000000,level_proxy=None if 40<=i<45 else float(np.clip(.15+.005*i+rng.normal(0,.01),0,1)),gt_level_proxy=.15+.005*i) for i in range(100)]
    else:
        with a.input.open(newline='',encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    factory=None
    if a.estimator:
        module,name=a.estimator.split(':');factory=getattr(importlib.import_module(module),name)
    result=evaluate(records,a.level_column,a.gt_column,factory)
    result['source']='synthetic_demo_not_real_validation' if a.demo else 'user_supplied_offline_csv'
    text=json.dumps(result,indent=2,allow_nan=False)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text,encoding='utf-8')
    else:print(text)

if __name__=='__main__':main()
