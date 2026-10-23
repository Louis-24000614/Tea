import numpy as np
from .fill_level import SingleFrameFillEstimator

class TemporalDifferenceFillEstimator:
    def __init__(self, window_frames=7): self.window_frames = window_frames; self.frames = []; self.single = SingleFrameFillEstimator()
    def estimate(self, image, roi):
        self.frames.append(np.asarray(image).astype(float)); self.frames = self.frames[-self.window_frames:]
        if len(self.frames) < 2: return self.single.estimate(image, roi)
        d = np.mean(np.abs(self.frames[-1] - self.frames[0]), axis=2); return self.single.estimate(d[..., None], roi)

class EMAFilter:
    def __init__(self, alpha=.25): self.alpha = alpha; self.value = None
    def update(self, x): self.value = float(x) if self.value is None else self.alpha * float(x) + (1 - self.alpha) * self.value; return self.value

class ConstantVelocityKalman1D:
    def __init__(self, process_noise=.001, measurement_noise=.01): self.x = np.zeros(2); self.P = np.eye(2); self.q = process_noise; self.r = measurement_noise; self.t = None
    def update(self, z, timestamp_ns):
        dt = 0.0 if self.t is None else max(0.0, (timestamp_ns - self.t) / 1e9); self.t = timestamp_ns; F = np.array([[1, dt], [0, 1.]]); self.x = F @ self.x; self.P = F @ self.P @ F.T + self.q * np.eye(2); H = np.array([[1., 0.]]); denom = float((H @ self.P @ H.T).item() + self.r); K = self.P @ H.T / denom; self.x = self.x + (K.flatten() * (z - self.x[0])); self.P = (np.eye(2) - K @ H) @ self.P; return float(self.x[0])
