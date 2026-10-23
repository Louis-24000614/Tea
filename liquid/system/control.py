"""Bounded offline actions: controllers accept state only, never plant objects."""
from dataclasses import dataclass
import math
from .interfaces import LiquidState

@dataclass(frozen=True)
class PourCommand:
    angular_velocity_deg_s: float
    return_upright: bool=False
    reason: str='feedback'
    def __post_init__(self) -> None:
        if not math.isfinite(self.angular_velocity_deg_s) or abs(self.angular_velocity_deg_s)>35:
            raise ValueError('command outside35deg/s bound')

class PourController:
    def __init__(self,target_proxy: float,compensate: bool=False,residual_horizon_s: float=.8,
                 open_loop: bool=False,open_loop_stop_s: float=6.,settings: dict | None=None):
        if not 0<target_proxy<=1:raise ValueError('target must be normalized proxy in(0,1]')
        self.target=target_proxy;self.compensate=compensate;self.horizon=residual_horizon_s
        self.settings=settings or {}
        self.open_loop=open_loop;self.stop_s=open_loop_stop_s;self.reset()
    def reset(self) -> None:self.stopped=False
    def act(self,state: LiquidState) -> PourCommand:
        if state.level_unit!='normalized_proxy':
            raise ValueError('controller requires normalized proxy state')
        t=state.timestamp
        if self.stopped:return PourCommand(-35,True,'latched_return')
        if t is None or not math.isfinite(t) or 'timestamp_rejected_no_state_mutation' in state.diagnostic_flags:
            self.stopped=True;return PourCommand(-35,True,'invalid_time_return')
        if self.open_loop:
            if t>=self.stop_s:
                self.stopped=True;return PourCommand(-35,True,'open_loop_timer')
            return PourCommand(self.settings.get('tilt_command_deg_s',25) if t<self.settings.get('open_loop_tilt_s',3.2) else 0,False,'open_loop_schedule')
        if state.estimated_level is None:
            return PourCommand(0,False,'no_initial_level_hold')
        if not math.isfinite(state.estimated_level) or (state.level_rate is not None and not math.isfinite(state.level_rate)):
            self.stopped=True;return PourCommand(-35,True,'nonfinite_state_return')
        age=state.time_since_valid
        if age is None or age>self.settings.get('stale_return_s',1.0):
            self.stopped=True;return PourCommand(-35,True,'stale_observation_return')
        if not state.observation_valid and state.estimator_name=='single':
            return PourCommand(0,False,'missing_frame_hold')
        forecast=state.estimated_level
        if self.compensate:
            forecast+=max(0.,min(.5,state.level_rate or 0.))*self.horizon
        error=self.target-forecast
        if error<=0:
            self.stopped=True;return PourCommand(-35,True,'predicted_target' if self.compensate else 'observed_target')
        near=error<self.settings.get('slowdown_proxy_margin',.08)
        speed=self.settings.get('near_target_command_deg_s',8) if near else self.settings.get('tilt_command_deg_s',25)
        limit=min(35.,self.settings.get('max_command_deg_s',35.))
        return PourCommand(max(-limit,min(limit,speed)),False,'approach_target' if near else 'pour')
