"""Guarded reuse of existing V1/V2 temporal filters; no retrospective smoothing."""
import math
import numpy as np
from .interfaces import LiquidStateEstimator,LiquidState,VisualObservation,LinearVolumeCalibration
from ..vision.temporal import EMAFilter,ConstantVelocityKalman1D

class SingleFrameEstimator(LiquidStateEstimator):
    name='single'
    def __init__(self,max_gap: float=2.0,calibration: LinearVolumeCalibration | None=None,
                 settings: dict | None=None):
        self.settings=settings or {};self.max_gap=self.settings.get('max_gap_reset_s',max_gap)
        self.calibration=calibration;self.reset()
    def reset(self) -> None:
        self.last_t=None;self.last_valid=None;self.level=None;self.rate=0.;self.std=None
        self.ema=EMAFilter(self.settings.get('ema_alpha',.25))
        self.kalman=ConstantVelocityKalman1D(self.settings.get('kalman_process_variance_per_update',.00005),self.settings.get('kalman_measurement_variance',.0004))
    def update(self,o: VisualObservation) -> LiquidState:
        flags=list(o.diagnostic_flags);t=o.timestamp
        if t is None or not math.isfinite(t) or (self.last_t is not None and t<=self.last_t):
            return LiquidState(self.level,self.rate,self.std,False,t,self.name,
                               diagnostic_flags=tuple(flags+['timestamp_rejected_no_state_mutation']))
        dt=0. if self.last_t is None else t-self.last_t
        if dt>self.max_gap:
            self.reset();dt=0.;flags.append('large_gap_reset')
        valid=(o.valid and o.level_unit=='normalized_proxy' and o.level_proxy is not None
               and math.isfinite(o.level_proxy) and 0<=o.level_proxy<=1
               and (o.confidence is None or math.isfinite(o.confidence) and 0<o.confidence<=1)
               and (o.visibility is None or math.isfinite(o.visibility) and 0<o.visibility<=1)
               and (o.uncertainty is None or math.isfinite(o.uncertainty) and o.uncertainty>=0))
        prior=self.level
        if valid:
            z=float(o.level_proxy)
            if self.name=='single':self.level=z
            elif self.name=='ema':self.level=self.ema.update(z)
            else:
                if self.level is None:
                    self.kalman.x=np.array([z,0.]);self.kalman.P=np.diag([.0004,.01]);self.kalman.t=int(round(t*1e9))
                    self.level=z
                else:self.level=self.kalman.update(z,int(round(t*1e9)))
            measurement_dt=0. if self.last_valid is None else t-self.last_valid
            self.rate=float(self.kalman.x[1]) if self.name=='kalman' else (0. if prior is None or measurement_dt<=0 else (self.level-prior)/measurement_dt)
            self.std=math.sqrt(max(0.,self.kalman.P[0,0])) if self.name=='kalman' else (o.uncertainty if o.uncertainty is not None else .02)
            self.last_valid=t
        else:
            flags.append('prediction_only')
            if self.name=='kalman' and self.level is not None:
                # Original helper has no missing-measurement API; reuse its CV state/q.
                f=np.array([[1.,dt],[0.,1.]])
                self.kalman.x=f@self.kalman.x
                self.kalman.P=f@self.kalman.P@f.T+self.kalman.q*np.eye(2)
                self.kalman.t=int(round(t*1e9));self.level=float(self.kalman.x[0]);self.rate=float(self.kalman.x[1])
                self.std=math.sqrt(max(0.,self.kalman.P[0,0]))
            elif self.std is not None:self.std=math.sqrt(self.std**2+.0001*dt)
        self.last_t=t
        if self.level is not None:self.level=float(np.clip(self.level,0.,1.))
        volume=self.calibration.volume(self.level) if self.calibration and self.level is not None else None
        return LiquidState(self.level,self.rate,self.std,valid,t,self.name,volume,
            'mL' if volume is not None else None,time_since_valid=None if self.last_valid is None else t-self.last_valid,
            diagnostic_flags=tuple(flags))

class EMAEstimator(SingleFrameEstimator): name='ema'
class KalmanEstimator(SingleFrameEstimator): name='kalman'
