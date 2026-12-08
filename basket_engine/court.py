"""Manual fixed-camera calibration and floor-coordinate projection."""
import math
import json
from pathlib import Path

class Court:
    def __init__(self, image_points, court_points, length=28.0, width=15.0):
        import numpy as np
        import cv2
        if len(image_points) != len(court_points) or len(image_points) < 4:
            raise ValueError("At least four matching, non-collinear floor points required")
        self.length, self.width = float(length), float(width)
        if not (math.isfinite(self.length) and math.isfinite(self.width) and self.length > 0 and self.width > 0):
            raise ValueError("Invalid court dimensions")
        src, dst = np.array(image_points, dtype=float), np.array(court_points, dtype=float)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or not (np.isfinite(src).all() and np.isfinite(dst).all()):
            raise ValueError("Invalid calibration points")
        self.matrix, _ = cv2.findHomography(src, dst, 0)
        if self.matrix is None or not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3:
            raise ValueError("Degenerate calibration")
        self.reprojection_rmse_m = float(np.sqrt(np.mean(np.sum((cv2.perspectiveTransform(src.reshape(-1,1,2), self.matrix).reshape(-1,2)-dst)**2, axis=1))))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def project(self, x, y):
        p = self.matrix @ [x, y, 1.]
        if abs(p[2]) < 1e-10:
            return None
        a, b = float(p[0]/p[2]), float(p[1]/p[2])
        if not (0 <= a <= self.length and 0 <= b <= self.width):
            return None
        return [round(a, 3), round(b, 3)]

def project_tracks(path, court):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["label"] != "person_track" or d.get("track_id") is None:
                continue
            x1, _, x2, y2 = d["bbox"]
            xy = court.project((x1+x2)/2, y2)
            if xy is not None:
                yield {"player_id": d["track_id"], "timestamp_ms": d["timestamp_ms"], "xy": xy}
