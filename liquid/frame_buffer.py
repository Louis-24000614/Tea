"""Thread-safe latest-frame buffer."""
from threading import Lock
from typing import Optional, Tuple
import numpy as np

class LatestFrameBuffer:
    def __init__(self) -> None:
        self._lock = Lock(); self._frame: Optional[np.ndarray] = None
        self._timestamp_ns: Optional[int] = None; self._frame_id = 0

    def put(self, frame: np.ndarray, timestamp_ns: int) -> int:
        if frame is None: raise ValueError("frame must not be None")
        with self._lock:
            self._frame = np.array(frame, copy=True); self._timestamp_ns = int(timestamp_ns); self._frame_id += 1
            return self._frame_id

    def snapshot(self) -> Optional[Tuple[np.ndarray, int, int]]:
        with self._lock:
            if self._frame is None or self._timestamp_ns is None: return None
            return self._frame.copy(), int(self._timestamp_ns), int(self._frame_id)

    get = snapshot
