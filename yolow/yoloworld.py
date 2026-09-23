#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目内的 YOLO-World 检测入口。

压缩包里没有原来的 yolow 目录，主程序仍然调用：
    YOLOWorldPredictor().predict_frame(frame, class_names, conf=...)

这里用 ultralytics 的 YOLO-World 补上这个接口。
检测权重默认是 yolov8s-worldv2.pt，首次运行时由 ultralytics 下载。
文本编码器优先使用项目根目录已有的 mobileclip2_b.ts。
"""

from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = "yolov8s-worldv2.pt"
LOCAL_MOBILECLIP = PROJECT_ROOT / "mobileclip2_b.ts"


class _Boxes:
    def __init__(self, cls, conf, xyxy):
        self.cls = cls
        self.conf = conf
        self.xyxy = xyxy


class _Masks:
    def __init__(self, data):
        self.data = data


class _FrameResult:
    def __init__(self, boxes, masks, names):
        self.boxes = boxes
        self.masks = masks
        self.names = names


class YOLOWorldPredictor:
    def __init__(self, weights: str = DEFAULT_WEIGHTS):
        from ultralytics import YOLO

        self._prepare_mobileclip()
        weight_path = Path(weights)
        if not weight_path.is_file():
            local = PROJECT_ROOT / weights
            weight_path = local if local.is_file() else Path(weights)
        self.model = YOLO(str(weight_path))

    def predict_frame(self, frame, classes, conf: float = 0.25):
        class_names = [str(name) for name in classes]
        if hasattr(self.model, "set_classes"):
            self.model.set_classes(class_names)

        predicted = self.model.predict(source=frame, conf=conf, verbose=False)
        return [self._to_frame_result(item, frame) for item in predicted]

    def visualize_results(self, results, frame):
        import cv2

        if not results:
            return frame
        res = results[0]
        if res.boxes is None:
            return frame

        plot = frame.copy()
        cls_ids = res.boxes.cls.int().cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        xyxys = res.boxes.xyxy.cpu().numpy()
        for i in range(len(cls_ids)):
            x1, y1, x2, y2 = map(int, xyxys[i])
            name = res.names[int(cls_ids[i])]
            cv2.rectangle(plot, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                plot,
                f"{name} {confs[i]:.2f}",
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        cv2.imshow("YOLO Result", plot)
        cv2.waitKey(1)
        return plot

    @staticmethod
    def _prepare_mobileclip():
        if not LOCAL_MOBILECLIP.is_file():
            return
        try:
            from ultralytics.utils import SETTINGS
        except Exception:
            return
        dest = Path(SETTINGS["weights_dir"]) / LOCAL_MOBILECLIP.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return
        dest.symlink_to(LOCAL_MOBILECLIP)

    @staticmethod
    def _to_frame_result(result, frame):
        names = getattr(result, "names", {}) or {}
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return _FrameResult(boxes=None, masks=None, names=names)

        mask_data = None
        masks = getattr(result, "masks", None)
        if masks is not None and getattr(masks, "data", None) is not None:
            mask_data = masks.data
        else:
            mask_data = YOLOWorldPredictor._masks_from_boxes(frame, boxes.xyxy)

        return _FrameResult(
            boxes=_Boxes(cls=boxes.cls, conf=boxes.conf, xyxy=boxes.xyxy),
            masks=_Masks(mask_data) if mask_data is not None else None,
            names=names,
        )

    @staticmethod
    def _masks_from_boxes(frame, xyxy):
        """检测模型没有实例分割时，用检测框生成掩码，供后面的三维质心使用。"""
        height, width = frame.shape[:2]
        boxes = xyxy.detach().cpu()
        masks = torch.zeros((len(boxes), height, width), dtype=torch.float32)
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            x1 = int(np.clip(x1, 0, width))
            x2 = int(np.clip(x2, 0, width))
            y1 = int(np.clip(y1, 0, height))
            y2 = int(np.clip(y2, 0, height))
            if x2 > x1 and y2 > y1:
                masks[i, y1:y2, x1:x2] = 1.0
        return masks
