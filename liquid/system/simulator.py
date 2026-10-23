"""Synthetic phenomenological dynamics only; not measured tea/fluid physics."""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
from .adapters import level_observation
from .control import PourCommand
from .interfaces import VisualObservation

@dataclass(frozen=True)
class DynamicsConfig:
    dt: float=.05
    duration_s: float=30.
    source_initial_ml: float=300.
    receiver_capacity_ml: float=200.
    max_angle_deg: float=80.
    onset_angle_deg: float=40.
    actuator_tau_s: float=.12
    startup_delay_s: float=.25
    flow_tau_s: float=.35
    stop_tau_s: float=.8
    max_flow_ml_s: float=40.
    flow_exponent: float=1.5
    noise_std: float=.0
    dropout_probability: float=.0
    jump_probability: float=.0
    jump_size: float=.35
    blackout_start_s: float=4.
    blackout_duration_s: float=0.
    flow_noise_fraction: float=.03
    def __post_init__(self) -> None:
        if self.dt<=0 or self.source_initial_ml<=0 or self.receiver_capacity_ml<=0:
            raise ValueError('positive timestep and capacities required')
        if min(self.actuator_tau_s,self.flow_tau_s,self.stop_tau_s)<=0:
            raise ValueError('positive time constants required')

@dataclass
class PlantState:
    angle_deg: float=0.
    angular_velocity_deg_s: float=0.
    source_remaining_ml: float=300.
    received_ml: float=0.
    outflow_ml_s: float=0.
    residual_after_stop_ml: float=0.
    spilled_ml: float=0.
    elapsed_s: float=0.
    stop_command_s: float | None=None

class PourSimulator:
    def __init__(self,config: DynamicsConfig,seed: int):
        self.config=config;self.state=PlantState(source_remaining_ml=config.source_initial_ml)
        n=int(math.ceil(config.duration_s/config.dt))+2;rng=np.random.default_rng(seed)
        self.disturbances=np.column_stack((rng.normal(size=n),rng.random(n),rng.random(n),rng.choice([-1.,1.],n),rng.normal(size=n)))
        self.disturbance_sha256=hashlib.sha256(self.disturbances.tobytes()).hexdigest()
        self.index=0;self.active_since=None;self.returning=False
    def observe(self) -> VisualObservation:
        s=self.state;c=self.config;noise,drop,jump,sign,_=self.disturbances[self.index]
        missing=drop<c.dropout_probability or c.blackout_start_s<=s.elapsed_s<c.blackout_start_s+c.blackout_duration_s
        z=s.received_ml/c.receiver_capacity_ml+c.noise_std*noise
        jumped=jump<c.jump_probability
        if jumped:z+=sign*c.jump_size
        # Sensor saturates at the top of the synthetic constant-section receiver.
        z=float(np.clip(z,0,1))
        return level_observation(self.index,s.elapsed_s,'synthetic_constant_section_sensor',None if missing else z,
            confidence=0. if missing else 1.,visibility=0. if missing else 1.,valid=not missing,
            flags=('synthetic_calibration_only',)+(('synthetic_jump',) if jumped else ()),uncertainty=c.noise_std)
    def step(self,command: PourCommand) -> PlantState:
        c=self.config;s=self.state;dt=c.dt
        if command.return_upright:
            self.returning=True
            if s.stop_command_s is None:s.stop_command_s=s.elapsed_s
        velocity=-35. if self.returning else command.angular_velocity_deg_s
        s.angular_velocity_deg_s+=(velocity-s.angular_velocity_deg_s)*(1-math.exp(-dt/c.actuator_tau_s))
        new_angle=float(np.clip(s.angle_deg+s.angular_velocity_deg_s*dt,0,c.max_angle_deg))
        if new_angle==s.angle_deg and (new_angle==0 or new_angle==c.max_angle_deg):s.angular_velocity_deg_s=0.
        s.angle_deg=new_angle
        if s.angle_deg>c.onset_angle_deg:
            if self.active_since is None:self.active_since=s.elapsed_s
        else:self.active_since=None
        drive=max(0.,(s.angle_deg-c.onset_angle_deg)/(c.max_angle_deg-c.onset_angle_deg))
        ready=self.active_since is not None and s.elapsed_s-self.active_since>=c.startup_delay_s
        desired=c.max_flow_ml_s*drive**c.flow_exponent*math.sqrt(s.source_remaining_ml/c.source_initial_ml) if ready and not self.returning else 0.
        desired*=max(0.,1+c.flow_noise_fraction*self.disturbances[self.index,4])
        tau=c.stop_tau_s if self.returning else c.flow_tau_s
        s.outflow_ml_s+=(desired-s.outflow_ml_s)*(1-math.exp(-dt/tau))
        poured=min(s.source_remaining_ml,max(0.,s.outflow_ml_s*dt));s.source_remaining_ml-=poured
        if self.returning:s.residual_after_stop_ml+=poured
        accepted=min(poured,max(0.,c.receiver_capacity_ml-s.received_ml))
        s.received_ml+=accepted;s.spilled_ml+=poured-accepted
        if s.source_remaining_ml<=1e-10:s.outflow_ml_s=0.
        s.elapsed_s+=dt;self.index+=1
        return s
