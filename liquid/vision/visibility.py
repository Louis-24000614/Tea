import numpy as np

class VisibilityEstimator:
    def estimate(self, image, roi, temporal_consistency=0.0, edge_strength=0.0):
        crop = np.asarray(image)[roi.y1:roi.y2, roi.x1:roi.x2].astype(float); contrast = float(np.std(crop) / (np.mean(crop) + 1e-6)); sat = float(np.mean(np.max(crop, 2) > 245)) if crop.ndim == 3 else 0.0
        score = .45 * min(1, contrast * 4) + .35 * max(0, min(1, edge_strength)) + .20 * max(0, min(1, temporal_consistency)) - .1 * sat
        return max(0.0, min(1.0, score))
