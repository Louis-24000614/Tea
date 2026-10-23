"""Contract/causality, missing data, conservation and no hardware integration tests."""
from dataclasses import replace
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from liquid import LatestFrameBuffer,EpisodeRecorder,LiquidEpisodeDataset
from liquid.vision.roi import CupROI
from liquid.system.interfaces import VisualObservation,LiquidState,LinearVolumeCalibration,LiquidStateEstimator
from liquid.system.adapters import level_observation,record_observation,geometry_observation,SingleFrameAdapter
from liquid.system.estimators import SingleFrameEstimator,EMAEstimator,KalmanEstimator
from liquid.system.control import PourController,PourCommand
from liquid.system.simulator import DynamicsConfig,PourSimulator

def obs(t: float,z: float | None=.4,valid: bool=True) -> VisualObservation:
    return level_observation(int(t*20),t,'test',z,valid=valid)

class SystemContracts(unittest.TestCase):
    def test_nan_inf_and_out_of_range_observations(self):
        for value in (math.nan,math.inf,-.1,1.1,None):
            self.assertFalse(level_observation(0,0,'test',value).valid)
    def test_units_are_not_volumes(self):
        a=SingleFrameEstimator().update(obs(0,.6));self.assertIsNone(a.estimated_volume)
        b=SingleFrameEstimator(calibration=LinearVolumeCalibration(200,'synthetic test')).update(obs(0,.6))
        self.assertEqual(b.estimated_volume,120)
    def test_invalid_confidence_uncertainty_or_visibility_is_excluded(self):
        for field,value in (('confidence',math.nan),('confidence',2.),('visibility',math.inf),('uncertainty',math.nan),('uncertainty',-.1)):
            state=KalmanEstimator().update(replace(obs(0),**{field:value}))
            self.assertFalse(state.observation_valid);self.assertIsNone(state.estimated_level)
    def test_timestamp_missing_stays_unknown(self):
        a=record_observation({'frame_id':10,'level':.5},'level','test')
        self.assertIsNone(a.timestamp);self.assertFalse(a.valid)
    def test_timestamp_subtraction_preserves_nanoseconds(self):
        origin=1791442297412848370
        a=record_observation({'frame_id':1,'timestamp_ns':str(origin+33333333),'z':.5},'z','test',origin)
        self.assertAlmostEqual(a.timestamp,.033333333,places=12)
    def test_geometry_does_not_invent_level(self):
        a=geometry_observation(dict(frame=1,prediction_original=[[0,1],[2,3],[4,5],[6,7]]))
        self.assertTrue(a.valid);self.assertIsNone(a.level_proxy);self.assertEqual(a.level_unit,'pixel_geometry_only')
        self.assertIsNone(KalmanEstimator().update(a).estimated_level)
    def test_nonincreasing_time_rejected_without_filter_mutation(self):
        for cls in (SingleFrameEstimator,EMAEstimator,KalmanEstimator):
            f=cls();f.update(obs(1,.3));before=f.level
            state=f.update(obs(.5,.9));self.assertFalse(state.observation_valid);self.assertEqual(f.level,before);self.assertEqual(f.last_t,1)
            self.assertFalse(f.update(obs(1,.9)).observation_valid)
    def test_long_gap_resets_and_reset_clears_sequence(self):
        for cls in (SingleFrameEstimator,EMAEstimator,KalmanEstimator):
            f=cls();f.update(obs(0,.1));s=f.update(obs(3,.8))
            self.assertIn('large_gap_reset',s.diagnostic_flags);self.assertAlmostEqual(s.estimated_level,.8)
            f.reset();self.assertIsNone(f.level);self.assertIsNone(f.last_t)
    def test_missing_frame_forecast_uncertainty_grows(self):
        f=KalmanEstimator();f.update(obs(0,.2));f.update(obs(.1,.25));p=f.std
        out=f.update(obs(.3,None,False));self.assertFalse(out.observation_valid)
        self.assertGreater(out.uncertainty,p);self.assertTrue(math.isfinite(out.estimated_level))
    def test_rate_after_dropout_uses_elapsed_time_since_last_measurement(self):
        f=SingleFrameEstimator();f.update(obs(0,.2));f.update(obs(.1,None,False));f.update(obs(.2,None,False))
        self.assertAlmostEqual(f.update(obs(.3,.23)).level_rate,.1)
        e=EMAEstimator();e.update(obs(0,.2));e.update(obs(.1,None,False));e.update(obs(.2,None,False))
        self.assertAlmostEqual(e.update(obs(.3,.23)).level_rate,.025)
    def test_causal_prefix_invariance(self):
        for cls in (SingleFrameEstimator,EMAEstimator,KalmanEstimator):
            f,g=cls(),cls();prefix=[obs(i/20,.1+i*.01) for i in range(6)]
            a=[f.update(o) for o in prefix];b=[g.update(o) for o in prefix]
            g.update(obs(.4,.99));self.assertEqual(a,b)
    def test_v0_buffer_and_v1_adapter(self):
        image=np.zeros((80,40,3),dtype=np.uint8);image[40:]=255
        buffer=LatestFrameBuffer();buffer.put(image,1000000000);image[0]=255
        saved,ns,frame=buffer.snapshot();self.assertFalse(saved[0].any())
        o=SingleFrameAdapter().estimate(saved,CupROI(0,0,40,80,5,75),frame,ns/1e9)
        self.assertTrue(o.valid);self.assertEqual(o.level_unit,'normalized_proxy')
    def test_v0_recorder_dataset_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            recorder=EpisodeRecorder(td);folder=recorder.start_episode({'source':'S1_test_synthetic'})
            recorder.record_frame(np.zeros((12,12,3),dtype=np.uint8),1234,1);recorder.stop_episode()
            d=LiquidEpisodeDataset(folder);self.assertEqual(d[0]['timestamp'],1234);self.assertTrue(math.isnan(d[0]['gt_volume']))

class ControlAndDynamics(unittest.TestCase):
    def state(self,level=.2,t=1,rate=.0):
        return LiquidState(level,rate,.02,True,t,'single',time_since_valid=0.)
    def test_action_bounds_and_wrong_units(self):
        with self.assertRaises(ValueError):PourCommand(36)
        with self.assertRaises(ValueError):PourCommand(math.nan)
        with self.assertRaises(ValueError):PourController(.5).act(replace(self.state(),level_unit='mL'))
    def test_openloop_is_observation_independent(self):
        a=PourController(.5,open_loop=True);b=PourController(.5,open_loop=True)
        for t in (0,2,4,7):
            self.assertEqual(a.act(self.state(.1,t)),b.act(self.state(.99,t)))
    def test_compensation_is_separate_switch(self):
        state=self.state(.46,rate=.1)
        self.assertFalse(PourController(.5,compensate=False).act(state).return_upright)
        self.assertTrue(PourController(.5,compensate=True).act(state).return_upright)
    def test_stale_and_nonfinite_state_return(self):
        self.assertTrue(PourController(.5).act(replace(self.state(),time_since_valid=1.1)).return_upright)
        self.assertTrue(PourController(.5).act(self.state(math.nan)).return_upright)
    def test_stop_latches_even_if_later_visual_dips(self):
        c=PourController(.5);self.assertTrue(c.act(self.state(.6)).return_upright)
        self.assertTrue(c.act(self.state(.1,2)).return_upright)
    def test_custom_estimator_requires_no_controller_change(self):
        class Partner(LiquidStateEstimator):
            def reset(self):self.calls=0
            def update(self,o):
                self.calls+=1
                return LiquidState(o.level_proxy,0.,.1,o.valid,o.timestamp,'partner',time_since_valid=0.)
        f=Partner();f.reset();s=f.update(obs(0,.2));self.assertFalse(PourController(.5).act(s).return_upright)
    def test_same_disturbances_despite_different_actions(self):
        a=PourSimulator(DynamicsConfig(noise_std=.01),42);b=PourSimulator(DynamicsConfig(noise_std=.01),42)
        a.step(PourCommand(25));b.step(PourCommand(0))
        self.assertEqual(a.disturbance_sha256,b.disturbance_sha256)
        self.assertTrue(np.array_equal(a.disturbances,b.disturbances))
    def test_mass_conservation_bounds_and_overflow(self):
        c=DynamicsConfig(receiver_capacity_ml=10);s=PourSimulator(c,42)
        for _ in range(400):
            p=s.step(PourCommand(25))
            self.assertAlmostEqual(c.source_initial_ml,p.source_remaining_ml+p.received_ml+p.spilled_ml,places=8)
            self.assertLessEqual(p.received_ml,10);self.assertGreaterEqual(p.source_remaining_ml,0)
        self.assertGreater(p.spilled_ml,0)
    def test_startup_delay_and_residual_flow(self):
        c=DynamicsConfig(startup_delay_s=.5,flow_noise_fraction=0);s=PourSimulator(c,0)
        while s.state.angle_deg<=c.onset_angle_deg:s.step(PourCommand(25))
        self.assertEqual(s.state.outflow_ml_s,0)
        for _ in range(50):s.step(PourCommand(25))
        before=s.state.received_ml;rate=s.state.outflow_ml_s;s.step(PourCommand(-35,True))
        self.assertGreater(s.state.received_ml,before);self.assertGreater(s.state.outflow_ml_s,0);self.assertLess(s.state.outflow_ml_s,rate)
        self.assertGreater(s.state.residual_after_stop_ml,0)
    def test_source_exhaustion_never_creates_liquid(self):
        s=PourSimulator(DynamicsConfig(source_initial_ml=5),0)
        for _ in range(500):s.step(PourCommand(25))
        self.assertLessEqual(s.state.received_ml,5+1e-8)
    def test_no_hardware_imports_in_system(self):
        root=Path(__file__).resolve().parents[1]/'liquid/system'
        for p in root.glob('*.py'):
            text=p.read_text();self.assertNotIn('controller.arm',text);self.assertNotIn('rclpy',text)

if __name__=='__main__':unittest.main()
