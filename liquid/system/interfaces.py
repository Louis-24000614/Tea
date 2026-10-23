"""Units and timestamps are explicit; absence of calibration stays unknown."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True)
class VisualObservation:
    frame_id: int
    timestamp: float | None  # seconds relative to sequence origin; None means unknown
    observation_source: str
    level_proxy: float | None
    level_unit: str = 'normalized_proxy'
    confidence: float | None = None  # source score, NOT probability of correctness
    uncertainty: float | None = None  # normalized proxy standard deviation
    valid: bool = True
    visibility: float | None = None
    geometry_points: tuple[tuple[float,float], ...] | None = None
    diagnostic_flags: tuple[str, ...] = ()

@dataclass(frozen=True)
class LiquidState:
    estimated_level: float | None
    level_rate: float | None
    uncertainty: float | None
    observation_valid: bool
    timestamp: float | None
    estimator_name: str
    estimated_volume: float | None = None
    volume_unit: str | None = None
    level_unit: str = 'normalized_proxy'
    time_since_valid: float | None = None
    diagnostic_flags: tuple[str, ...] = ()

class LiquidStateEstimator(ABC):
    """One instance per sequence. update is causal; reset clears all history.

    Implementations may return prediction-only states with observation_valid=False.
    Unknown or non-increasing timestamps must not advance internal state. Uncertainty
    is a normalized-level standard deviation (heuristic unless separately calibrated).
    No simulator truth or action history is supplied to this API.
    """
    @abstractmethod
    def reset(self) -> None: ...
    @abstractmethod
    def update(self, observation: VisualObservation) -> LiquidState: ...

@dataclass(frozen=True)
class LinearVolumeCalibration:
    """Explicit only: synthetic constant-section simulator or measured vessel model."""
    capacity_ml: float
    provenance: str
    def __post_init__(self) -> None:
        if self.capacity_ml <= 0 or not self.provenance:
            raise ValueError('positive capacity and calibration provenance required')
    def volume(self, level: float) -> float:
        return level*self.capacity_ml
