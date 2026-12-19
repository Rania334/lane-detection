"""Lane detection: edges -> region of interest -> Hough lines -> one line per side.

Based on simple-lane-detection by Kemal Ficici (MIT licence, see LICENSE).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Line = tuple[float, float]  # x = a * y + b


@dataclass(frozen=True)
class Settings:
    blur_size: int = 5
    canny_low: int = 50
    canny_high: int = 150
    # Region of interest as fractions of (width, height), so any resolution works.
    roi: tuple = ((0.05, 1.0), (0.45, 0.60), (0.55, 0.60), (0.97, 1.0))
    hough_threshold: int = 30
    min_line_length: float = 0.04   # fraction of frame width
    max_line_gap: float = 0.10      # fraction of frame width
    min_slope: float = 0.4          # ignore near-horizontal lines (shadows, bumpers)
    max_slope: float = 3.0
    lane_top: float = 0.62          # draw lanes from the bottom up to here
    smoothing: float = 0.25         # weight of the new frame, 1.0 = no smoothing
    max_missed: int = 8             # frames a lost lane is remembered


@dataclass
class LaneResult:
    left: Line | None
    right: Line | None
    width: int
    height: int

    @property
    def offset_px(self) -> float | None:
        """Camera centre minus lane centre at the bottom of the frame.

        Positive means the car is to the right of the lane centre.
        None unless both lanes are visible.
        """
        if self.left is None or self.right is None:
            return None
        lane_center = (x_at(self.left, self.height) + x_at(self.right, self.height)) / 2
        return self.width / 2 - lane_center

    @property
    def offset_ratio(self) -> float | None:
        """Offset as a fraction of the lane width, independent of resolution."""
        if self.offset_px is None:
            return None
        lane_width = x_at(self.right, self.height) - x_at(self.left, self.height)
        return self.offset_px / lane_width if lane_width > 0 else None


def x_at(line: Line, y: float) -> float:
    return line[0] * y + line[1]


def find_edges(frame: np.ndarray, s: Settings) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (s.blur_size, s.blur_size), 0), s.canny_low, s.canny_high)


def mask_region(edges: np.ndarray, s: Settings) -> np.ndarray:
    height, width = edges.shape
    corners = np.array([[(round(x * width), round(y * height)) for x, y in s.roi]], dtype=np.int32)
    return cv2.bitwise_and(edges, cv2.fillPoly(np.zeros_like(edges), corners, 255))


def split_sides(segments, width: int, s: Settings) -> tuple[list, list]:
    """Sort segments into left and right lane by slope and by which half they are in."""
    left, right = [], []
    for x1, y1, x2, y2 in segments:
        if x1 == x2:
            continue  # vertical: slope undefined
        slope = (y2 - y1) / (x2 - x1)
        if not s.min_slope <= abs(slope) <= s.max_slope:
            continue
        middle = (x1 + x2) / 2
        if slope < 0 and middle < width * 0.55:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and middle > width * 0.45:
            right.append((x1, y1, x2, y2))
    return left, right


def fit_line(segments) -> Line | None:
    """Average the segments into one line; longer segments count more."""
    if not segments:
        return None
    lines, weights = [], []
    for x1, y1, x2, y2 in segments:
        a = (x2 - x1) / (y2 - y1)
        lines.append((a, x1 - a * y1))
        weights.append(np.hypot(x2 - x1, y2 - y1))
    a, b = np.average(lines, axis=0, weights=weights)
    return float(a), float(b)


class LaneDetector:
    """Detects lanes frame by frame and smooths them over time."""

    def __init__(self, settings: Settings = Settings()):
        self.settings = settings
        self._lanes: dict[str, Line | None] = {"left": None, "right": None}
        self._missed = {"left": 0, "right": 0}

    def detect(self, frame: np.ndarray) -> LaneResult:
        s = self.settings
        height, width = frame.shape[:2]
        edges = mask_region(find_edges(frame, s), s)
        segments = cv2.HoughLinesP(edges, 2, np.pi / 180, s.hough_threshold,
                                   minLineLength=s.min_line_length * width,
                                   maxLineGap=s.max_line_gap * width)
        segments = [] if segments is None else segments.reshape(-1, 4).astype(float)
        left, right = split_sides(segments, width, s)
        return LaneResult(self._smooth("left", fit_line(left)), self._smooth("right", fit_line(right)),
                          width, height)

    def _smooth(self, side: str, new: Line | None) -> Line | None:
        old = self._lanes[side]
        if new is None:
            self._missed[side] += 1
            if self._missed[side] > self.settings.max_missed:
                self._lanes[side] = None
        else:
            self._missed[side] = 0
            w = self.settings.smoothing
            self._lanes[side] = new if old is None else tuple(w * n + (1 - w) * o for n, o in zip(new, old))
        return self._lanes[side]

    def draw(self, frame: np.ndarray, result: LaneResult) -> np.ndarray:
        height, width = frame.shape[:2]
        top = round(self.settings.lane_top * height)
        thickness = max(2, width // 120)

        def ends(line):
            return (round(x_at(line, height)), height), (round(x_at(line, top)), top)

        overlay = frame.copy()
        if result.left and result.right:
            polygon = np.array([*ends(result.left), *reversed(ends(result.right))], dtype=np.int32)
            cv2.fillPoly(overlay, [polygon], (80, 160, 60))
        output = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
        for line in (result.left, result.right):
            if line:
                cv2.line(output, *ends(line), (0, 0, 255), thickness, cv2.LINE_AA)

        if result.offset_ratio is None:
            text = "Lane not found"
        else:
            side = "right" if result.offset_px > 0 else "left"
            text = f"{abs(result.offset_px):.0f} px {side} of centre ({abs(result.offset_ratio):.0%} of lane)"
        scale = width / 1100
        for color, extra in (((0, 0, 0), 3), ((255, 255, 255), 0)):
            cv2.putText(output, text, (round(0.02 * width), round(0.07 * height)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, max(1, round(2 * scale)) + extra, cv2.LINE_AA)
        return output
