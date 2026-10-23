import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image

class LiquidEpisodeDataset:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        with (self.path / "telemetry.csv").open(newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        self.frame_paths = sorted((self.path / "frames").glob("*.jpg"))
        if len(self.rows) != len(self.frame_paths):
            raise ValueError(f"frames/telemetry mismatch: {len(self.frame_paths)} vs {len(self.rows)}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image = __import__("numpy").array(Image.open(self.frame_paths[index]).convert("RGB"))[:, :, ::-1]
        def value(key: str) -> float:
            return float(row[key])
        return {
            "image": image,
            "timestamp": int(row["timestamp_ns"]),
            "robot_state": {key: value(key) for key in ("robot_x", "robot_y", "robot_z", "robot_qx", "robot_qy", "robot_qz", "robot_qw")},
            "action_state": {"phase": row["pour_phase"], "commanded_angle_deg": value("commanded_angle_deg"), "commanded_speed": value("commanded_speed"), "pour_coef": value("pour_coef")},
            "gt_mass": value("gt_mass_g"),
            "gt_volume": value("gt_volume_ml"),
            "frame_id": int(row["frame_id"]),
        }
