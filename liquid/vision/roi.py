from dataclasses import dataclass

@dataclass
class CupROI:
    x1: int; y1: int; x2: int; y2: int; cup_top_y: float; cup_bottom_y: float
    def pixel_y_to_fill_ratio(self, y):
        d = float(self.cup_bottom_y - self.cup_top_y)
        if d <= 0: raise ValueError("cup_bottom_y must exceed cup_top_y")
        return min(1.0, max(0.0, (self.cup_bottom_y - float(y)) / d))
