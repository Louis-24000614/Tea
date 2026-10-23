import numpy as np

class SingleFrameFillEstimator:
    def __init__(self, margin_px=5): self.margin_px = margin_px
    def estimate(self, image, roi):
        a = np.asarray(image); gray = a.mean(2) if a.ndim == 3 else a.astype(float)
        x1, x2 = max(0, roi.x1), min(gray.shape[1], roi.x2); t, b = int(roi.cup_top_y), int(roi.cup_bottom_y)
        crop = gray[t:b + 1, x1:x2]; g = np.abs(np.diff(crop, axis=0)).mean(1) if len(crop) > 1 else np.array([])
        if not len(g): return {"liquid_y": float("nan"), "fill_ratio": float("nan"), "confidence": 0.0}
        lo = min(self.margin_px, len(g) - 1); hi = max(lo + 1, len(g) - self.margin_px); idx = lo + int(np.argmax(g[lo:hi])); y = t + idx
        sharp = float(g[idx] / (g.max() + 1e-9)); return {"liquid_y": float(y), "fill_ratio": roi.pixel_y_to_fill_ratio(y), "confidence": max(0.0, min(1.0, sharp))}
