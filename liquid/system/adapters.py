"""Adapters reuse V0/V1 records without assuming pixels or proxy levels are mL."""
import math
from .interfaces import VisualObservation
from ..vision.fill_level import SingleFrameFillEstimator
from ..vision.visibility import VisibilityEstimator

def finite(value: object) -> float | None:
    try: number=float(value)
    except (ValueError,TypeError): return None
    return number if math.isfinite(number) else None

def level_observation(frame_id: int, timestamp: float | None, source: str,
                      level: object, confidence: object=None, visibility: object=None,
                      valid: bool=True, flags: tuple[str,...]=(),
                      uncertainty: float | None=None) -> VisualObservation:
    z=finite(level);c=finite(confidence);v=finite(visibility);t=finite(timestamp)
    diagnostics=list(flags)
    if z is None or not 0<=z<=1:
        valid=False;z=None;diagnostics.append('missing_or_out_of_range_level')
    if t is None: valid=False;diagnostics.append('unknown_timestamp')
    if c is not None and not 0<=c<=1: valid=False;diagnostics.append('invalid_confidence')
    if v is not None and not 0<=v<=1: valid=False;diagnostics.append('invalid_visibility')
    if c is not None and c<=0: valid=False
    if v is not None and v<=0: valid=False
    return VisualObservation(frame_id,t,source,z,confidence=c,uncertainty=uncertainty,
                             valid=valid,visibility=v,diagnostic_flags=tuple(diagnostics))

class SingleFrameAdapter:
    def __init__(self) -> None:
        self.model=SingleFrameFillEstimator();self.visibility=VisibilityEstimator()
    def estimate(self,image,roi,frame_id: int,timestamp: float | None) -> VisualObservation:
        r=self.model.estimate(image,roi)
        return level_observation(frame_id,timestamp,'V1_single_frame',r['fill_ratio'],
                                 r['confidence'],self.visibility.estimate(image,roi),
                                 flags=('uncalibrated_visual_proxy',))

def record_observation(row: dict, level_field: str, source: str,
                       origin_ns: int | None=None, timestamp_ns: object=None,
                       confidence_field: str | None=None,
                       visibility_field: str | None=None) -> VisualObservation:
    raw=row.get('timestamp_ns') if timestamp_ns is None else timestamp_ns
    # Integer subtraction first preserves sub-frame precision at epoch-scale ns.
    try: t=(int(raw)-origin_ns)/1e9 if origin_ns is not None else None
    except (TypeError,ValueError):t=None
    return level_observation(int(row['frame_id']),t,source,row.get(level_field),
        row.get(confidence_field) if confidence_field else None,
        row.get(visibility_field) if visibility_field else None,
        flags=('uncalibrated_visual_proxy',))

def geometry_observation(row: dict,timestamp: float | None=None) -> VisualObservation:
    raw=row.get('prediction_original',[])
    points=tuple(tuple(float(x) for x in p) for p in raw)
    valid=len(points)==4 and all(len(p)==2 and all(math.isfinite(x) for x in p) for p in points)
    return VisualObservation(int(row['frame']),finite(timestamp),'DTLD_geometry',None,
        level_unit='pixel_geometry_only',valid=valid,geometry_points=points,
        diagnostic_flags=('geometry_only_no_level_or_volume_mapping',)+(() if timestamp is not None else ('unknown_timestamp',)))
