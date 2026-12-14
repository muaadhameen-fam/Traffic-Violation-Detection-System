"""2D geometric utilities for arbitrary-angle stopline crossing detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .config import DirectionMode, StopLineConfig


Point = Tuple[float, float]


@dataclass(frozen=True)
class CrossingCheck:
    crossed: bool
    crossing_point: Optional[Point] = None
    prev_distance: float = 0.0
    curr_distance: float = 0.0
    segment_t: float = 0.0
    subframe_alpha: float = 1.0


def _direction_vector(direction: DirectionMode) -> Optional[Point]:
    mapping = {
        DirectionMode.RIGHT_TO_LEFT: (-1.0, 0.0),
        DirectionMode.LEFT_TO_RIGHT: (1.0, 0.0),
        DirectionMode.TOP_TO_BOTTOM: (0.0, 1.0),
        DirectionMode.BOTTOM_TO_TOP: (0.0, -1.0),
        DirectionMode.ANY: None,
    }
    return mapping[direction]


class StopLineGeometry:
    """Precomputed geometry for an oriented stopline segment."""

    def __init__(self, config: StopLineConfig) -> None:
        self.config = config
        self.p1 = config.p1
        self.p2 = config.p2
        dx = self.p2[0] - self.p1[0]
        dy = self.p2[1] - self.p1[1]
        self.length = math.hypot(dx, dy)
        if self.length < 1e-6:
            raise ValueError("Stop line endpoints must be distinct.")

        self.tangent: Point = (dx / self.length, dy / self.length)
        n_a: Point = (-self.tangent[1], self.tangent[0])
        n_b: Point = (self.tangent[1], -self.tangent[0])

        v_dir = _direction_vector(config.direction)
        if v_dir is None:
            self.normal = n_a
        else:
            dot_a = n_a[0] * v_dir[0] + n_a[1] * v_dir[1]
            dot_b = n_b[0] * v_dir[0] + n_b[1] * v_dir[1]
            self.normal = n_a if dot_a >= dot_b else n_b
        self.v_dir = v_dir

    def signed_distance(self, pt: Point) -> float:
        """Signed perpendicular distance from pt to the stopline.

        Negative = approach side; positive = crossed/violation side (for directional modes).
        """
        return (pt[0] - self.p1[0]) * self.normal[0] + (pt[1] - self.p1[1]) * self.normal[1]

    def projection_t(self, pt: Point) -> float:
        """Normalized projection along P1 -> P2 (0 at P1, 1 at P2)."""
        return ((pt[0] - self.p1[0]) * self.tangent[0] + (pt[1] - self.p1[1]) * self.tangent[1]) / self.length

    def check_crossing(self, prev_pt: Point, curr_pt: Point) -> CrossingCheck:
        """Return whether motion from prev_pt to curr_pt crosses the stopline segment."""
        d0 = self.signed_distance(prev_pt)
        d1 = self.signed_distance(curr_pt)

        if self.config.direction == DirectionMode.ANY:
            crossed_halfspace = (d0 <= 0.0 < d1) or (d0 >= 0.0 > d1)
        else:
            crossed_halfspace = d0 <= 0.0 < d1

        if not crossed_halfspace:
            return CrossingCheck(crossed=False, prev_distance=d0, curr_distance=d1)

        denom = d1 - d0
        if abs(denom) < 1e-9:
            return CrossingCheck(crossed=False, prev_distance=d0, curr_distance=d1)

        alpha = max(0.0, min(1.0, -d0 / denom))
        cross_x = prev_pt[0] + alpha * (curr_pt[0] - prev_pt[0])
        cross_y = prev_pt[1] + alpha * (curr_pt[1] - prev_pt[1])
        cross_pt = (cross_x, cross_y)
        seg_t = self.projection_t(cross_pt)

        margin = self.config.segment_margin
        if not (-margin <= seg_t <= 1.0 + margin):
            return CrossingCheck(
                crossed=False,
                crossing_point=cross_pt,
                prev_distance=d0,
                curr_distance=d1,
                segment_t=seg_t,
            )

        return CrossingCheck(
            crossed=True,
            crossing_point=cross_pt,
            prev_distance=d0,
            curr_distance=d1,
            segment_t=seg_t,
            subframe_alpha=alpha,
        )


def get_bbox_anchor(xyxy: Tuple[float, float, float, float], mode: str = "bottom_center") -> Point:
    """Compute tracking anchor point from (x1, y1, x2, y2) bounding box."""
    x1, y1, x2, y2 = xyxy
    cx = 0.5 * (x1 + x2)
    if mode == "center":
        return (cx, 0.5 * (y1 + y2))
    # Default: bottom_center (near road contact / tires)
    return (cx, float(y2))
