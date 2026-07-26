"""
shapes.py

Target shapes for the tracing-accuracy study, and the scoring logic
that turns a user's traced path into numbers.

Metrics computed per trial:
  - mean_deviation_px:  average distance from each traced point to the
                         nearest point on the target outline (lower = better)
  - max_deviation_px:   worst-case deviation
  - coverage_pct:       fraction of the target outline that had a traced
                         point come within a tolerance distance of it
                         (measures whether the whole shape got traced,
                         not just part of it)
  - duration_s:         time taken to complete the trace
  - path_length_px:     total length of the traced path (a very jittery
                         or roundabout trace will be much longer than
                         the target's own perimeter)
"""

import math
import time
import numpy as np


def _resample(points, n):
    """Evenly resample a closed polyline to n points, for fair
    point-to-point comparisons regardless of how densely the original
    was sampled."""
    pts = np.array(points, dtype=float)
    seg_lengths = np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg_lengths)])
    total = cum[-1]
    if total == 0:
        return np.tile(pts[0], (n, 1))
    targets = np.linspace(0, total, n, endpoint=False)
    out = np.zeros((n, 2))
    for i, t in enumerate(targets):
        idx = np.searchsorted(cum, t, side="right") - 1
        idx = min(idx, len(pts) - 2) if len(pts) > 1 else 0
        seg_t = (t - cum[idx]) / seg_lengths[idx] if seg_lengths[idx] > 0 else 0
        out[i] = pts[idx] + seg_t * (pts[(idx + 1) % len(pts)] - pts[idx])
    return out


class TargetShape:
    def __init__(self, name, points):
        """points: list of (x, y) forming a closed outline."""
        self.name = name
        self.points = points

    def draw(self, frame, color=(0, 165, 255), thickness=2):
        import cv2
        pts = np.array(self.points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], isClosed=True, color=color,
                      thickness=thickness, lineType=cv2.LINE_AA)
        return frame

    @classmethod
    def circle(cls, cx, cy, r, n=72):
        pts = [(cx + r * math.cos(2 * math.pi * i / n),
                cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        return cls("circle", pts)

    @classmethod
    def star(cls, cx, cy, r_outer, r_inner=None, points_n=5):
        if r_inner is None:
            r_inner = r_outer * 0.45
        pts = []
        for i in range(points_n * 2):
            r = r_outer if i % 2 == 0 else r_inner
            angle = math.pi / 2 + i * math.pi / points_n
            pts.append((cx + r * math.cos(angle), cy - r * math.sin(angle)))
        return cls("star", pts)

    @classmethod
    def square(cls, cx, cy, side):
        h = side / 2
        return cls("square", [(cx - h, cy - h), (cx + h, cy - h),
                               (cx + h, cy + h), (cx - h, cy + h)])


class TraceTrial:
    """Tracks one attempt at tracing a target shape."""

    def __init__(self, target: TargetShape, tolerance_px=25):
        self.target = target
        self.tolerance_px = tolerance_px
        self.traced_points = []
        self.start_time = None
        self.end_time = None

    def start(self):
        self.start_time = time.time()
        self.traced_points = []

    def add_point(self, point):
        if self.start_time is None:
            self.start()
        self.traced_points.append(point)

    def finish(self):
        self.end_time = time.time()

    def score(self):
        """Compute accuracy metrics. Returns a dict; call after finish()."""
        if len(self.traced_points) < 2:
            return None

        target_pts = _resample(self.target.points, 200)
        traced = np.array(self.traced_points, dtype=float)

        # For each traced point, distance to nearest target point.
        # (Brute force -- fine at this scale: ~hundreds of points.)
        dists_to_target = np.min(
            np.linalg.norm(traced[:, None, :] - target_pts[None, :, :], axis=2),
            axis=1,
        )
        # For each target point, distance to nearest traced point
        # (this is what coverage is based on).
        dists_from_target = np.min(
            np.linalg.norm(target_pts[:, None, :] - traced[None, :, :], axis=2),
            axis=1,
        )

        covered = np.sum(dists_from_target <= self.tolerance_px)
        path_length = float(np.sum(np.linalg.norm(np.diff(traced, axis=0), axis=1)))
        duration = (self.end_time or time.time()) - (self.start_time or time.time())

        return {
            "shape": self.target.name,
            "mean_deviation_px": round(float(np.mean(dists_to_target)), 2),
            "max_deviation_px": round(float(np.max(dists_to_target)), 2),
            "coverage_pct": round(float(100.0 * covered / len(target_pts)), 1),
            "duration_s": round(duration, 2),
            "path_length_px": round(path_length, 1),
            "n_traced_points": len(self.traced_points),
        }
