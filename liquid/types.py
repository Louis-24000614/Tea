"""Small, serialization-friendly data structures for PourWorld V0."""
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

@dataclass
class LiquidFrame:
    timestamp_ns: int
    frame_id: int
    image_bgr: np.ndarray

@dataclass
class RobotStateSample:
    timestamp_ns: int
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    joint_positions: Optional[List[float]] = None

@dataclass
class PourActionSample:
    timestamp_ns: int
    phase: str = "idle"
    commanded_angle_deg: Optional[float] = None
    commanded_speed: Optional[float] = None
    pour_coef: Optional[float] = None
    VALID_PHASES = frozenset({"idle", "approach", "tilt", "hold", "return", "done"})

    def __post_init__(self) -> None:
        if self.phase not in self.VALID_PHASES:
            raise ValueError(f"unsupported pour phase: {self.phase}")
