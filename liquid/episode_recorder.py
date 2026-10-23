import csv
import json
import math
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .types import PourActionSample, RobotStateSample

TELEMETRY_FIELDS = [
    "timestamp_ns", "frame_id", "robot_x", "robot_y", "robot_z",
    "robot_qx", "robot_qy", "robot_qz", "robot_qw", "pour_phase",
    "commanded_angle_deg", "commanded_speed", "pour_coef", "gt_mass_g", "gt_volume_ml",
]

class GroundTruthProvider(ABC):
    @abstractmethod
    def read(self, timestamp_ns: int) -> tuple[float, float]:
        raise NotImplementedError

class NullGroundTruthProvider(GroundTruthProvider):
    def read(self, timestamp_ns: int) -> tuple[float, float]:
        return math.nan, math.nan

def _nan(value: Optional[float]) -> float:
    return math.nan if value is None else float(value)

class EpisodeRecorder:
    def __init__(self, output_root: str | Path, jpeg_quality: int = 95) -> None:
        self.output_root = Path(output_root)
        self.jpeg_quality = int(jpeg_quality)
        self.episode_dir = None
        self.frames_dir = None
        self._telemetry = None
        self._events = None
        self._count = 0
        self._metadata: dict[str, Any] = {}

    @property
    def active(self) -> bool:
        return self.episode_dir is not None

    def start_episode(self, metadata: Optional[dict[str, Any]] = None) -> Path:
        if self.active:
            raise RuntimeError("episode already active")
        now = datetime.now(timezone.utc)
        episode_id = f"episode_{now.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}"
        self.episode_dir = self.output_root / episode_id
        self.frames_dir = self.episode_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=False)
        self._metadata = {"schema_version": "liquid_v0", "episode_id": episode_id, "created_at": now.isoformat(), "source": None, "fps": 30, "image_width": None, "image_height": None, "liquid_type": None, "source_container": None, "target_container": None, "target_volume_ml": None, "target_fill_ratio": None, "notes": ""}
        if metadata:
            self._metadata.update(metadata)
        (self.episode_dir / "metadata.json").write_text(json.dumps(self._metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        self._telemetry = (self.episode_dir / "telemetry.csv").open("w", newline="", encoding="utf-8")
        self._events = (self.episode_dir / "events.jsonl").open("w", encoding="utf-8")
        csv.DictWriter(self._telemetry, fieldnames=TELEMETRY_FIELDS).writeheader()
        self._count = 0
        self.log_event("episode_start")
        return self.episode_dir

    def record_frame(self, image_bgr, timestamp_ns: int, frame_id: int, robot_state: Optional[RobotStateSample] = None, action_state: Optional[PourActionSample] = None, ground_truth: Optional[GroundTruthProvider] = None) -> Path:
        if not self.active or self.frames_dir is None or self._telemetry is None:
            raise RuntimeError("start_episode() first")
        path = self.frames_dir / f"{self._count:06d}.jpg"
        # PIL keeps the core recorder usable on machines without OpenCV.
        Image.fromarray(image_bgr[:, :, ::-1]).save(path, format="JPEG", quality=self.jpeg_quality)
        action = action_state or PourActionSample(timestamp_ns=int(timestamp_ns))
        state = robot_state
        gt_mass, gt_volume = (ground_truth or NullGroundTruthProvider()).read(int(timestamp_ns))
        row = {"timestamp_ns": int(timestamp_ns), "frame_id": int(frame_id), "robot_x": _nan(state.x if state else None), "robot_y": _nan(state.y if state else None), "robot_z": _nan(state.z if state else None), "robot_qx": _nan(state.qx if state else None), "robot_qy": _nan(state.qy if state else None), "robot_qz": _nan(state.qz if state else None), "robot_qw": _nan(state.qw if state else None), "pour_phase": action.phase, "commanded_angle_deg": _nan(action.commanded_angle_deg), "commanded_speed": _nan(action.commanded_speed), "pour_coef": _nan(action.pour_coef), "gt_mass_g": float(gt_mass), "gt_volume_ml": float(gt_volume)}
        csv.DictWriter(self._telemetry, fieldnames=TELEMETRY_FIELDS).writerow(row)
        self._telemetry.flush()
        self._count += 1
        if self._count == 1:
            self._metadata["image_height"], self._metadata["image_width"] = image_bgr.shape[:2]
            (self.episode_dir / "metadata.json").write_text(json.dumps(self._metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def log_event(self, event: str, timestamp_ns: Optional[int] = None, **payload: Any) -> None:
        if self._events is None:
            raise RuntimeError("start_episode() first")
        record = {"timestamp_ns": int(timestamp_ns or time.time_ns()), "event": event, **payload}
        self._events.write(json.dumps(record, ensure_ascii=False) + chr(10))
        self._events.flush()

    def stop_episode(self) -> Optional[Path]:
        if not self.active:
            return None
        path = self.episode_dir
        try:
            self.log_event("episode_end")
        finally:
            if self._telemetry:
                self._telemetry.close()
            if self._events:
                self._events.close()
            self.episode_dir = None
            self.frames_dir = None
            self._telemetry = None
            self._events = None
        return path
