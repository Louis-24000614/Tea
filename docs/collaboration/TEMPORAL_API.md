# Temporal Estimator API for B3 integration

Software lives in `liquid/system/`. Implement `LiquidStateEstimator.reset()` and
`update(VisualObservation) -> LiquidState`. One instance per episode; reset at each
new sequence. The controller accepts this state without knowing the model type.

Input: frame_id integer; timestamp seconds relative to a declared sequence origin
(None if unknown); observation_source string; normalized level_proxy or None;
level_unit; confidence and visibility in[0,1] or None; uncertainty as proxy-level
standard deviation or None; valid bool; optional named ABCD pixel geometry; flags.
Confidence is a source score, not calibrated accuracy. Unknown remains unknown.

Output: causal estimated_level, level_rate in proxy units/second, uncertainty in
proxy units, current observation_valid, timestamp, estimator_name, time_since_valid,
optional estimated_volume/volume_unit ONLY with explicit calibration provenance.
Prediction-only states must mark observation_valid=False. Do not use future frames.
Reject unknown/non-increasing timestamps without mutating state. Baselines reset
after gaps>2s, hold/predict across shorter gaps, and increase uncertainty on missing
measurements. A collaborator may choose another policy but must declare/test it.

```python
from liquid.system.interfaces import LiquidStateEstimator, VisualObservation, LiquidState
from liquid.system.estimators import KalmanEstimator
from liquid.system.control import PourController
from liquid.system.adapters import level_observation

class PartnerEstimator(LiquidStateEstimator):
    # Runnable integration example; replace the implementation with a causal model.
    def __init__(self):
        self.model = KalmanEstimator()
    def reset(self):
        self.model.reset()
    def update(self, observation: VisualObservation) -> LiquidState:
        return self.model.update(observation)

estimator = PartnerEstimator()
controller = PourController(target_proxy=0.6, compensate=True)
estimator.reset()
observation = level_observation(0, 0.0, 'partner_input', 0.2)
state = estimator.update(observation)
offline_command = controller.act(state)  # log only; no hardware sender exists here
```

To add B3 to the existing simulation runner, add the class to ESTIMATORS and its
estimator name/compensation switches to ARMS in tools/run_system_s1.py. No changes
to control.py or simulator.py are required. For measured RGB input, reuse V0's
LatestFrameBuffer snapshot plus SingleFrameAdapter. Existing EpisodeRecorder and
LiquidEpisodeDataset remain the collection/storage path. V1/V2 CSV adapters use
integer-nanosecond subtraction before seconds conversion. DTLD adapter retains
pixel geometry only, without a fabricated liquid-level or volume mapping.
