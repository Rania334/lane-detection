import cv2
import numpy as np
import pytest

from lane_detection.pipeline import LaneDetector, LaneResult, Settings, fit_line, split_sides, x_at


def road(width=960, height=540, shift=0, left=True, right=True):
    frame = np.full((height, width, 3), 60, np.uint8)
    middle = width / 2 + shift
    for draw, sign in ((left, -1), (right, 1)):
        if draw:
            bottom = (round(middle + sign * 0.33 * width), height)
            top = (round(middle + sign * 0.04 * width), round(0.6 * height))
            cv2.line(frame, bottom, top, (255, 255, 255), width // 120)
    return frame


@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (640, 360)])
def test_centred_car_has_almost_no_offset_at_any_resolution(size):
    result = LaneDetector().detect(road(*size))
    assert abs(result.offset_ratio) < 0.02


def test_offset_sign():
    # lane centre moved left, so the car is on the right of it
    assert LaneDetector().detect(road(shift=-60)).offset_px == pytest.approx(60, abs=12)
    assert LaneDetector().detect(road(shift=60)).offset_px == pytest.approx(-60, abs=12)


def test_one_missing_lane_gives_no_offset():
    result = LaneDetector().detect(road(right=False))
    assert result.left is not None and result.right is None and result.offset_px is None


def test_empty_road():
    result = LaneDetector().detect(np.full((540, 960, 3), 60, np.uint8))
    assert result.left is None and result.right is None


def test_lost_lane_is_remembered_then_forgotten():
    detector = LaneDetector(Settings(max_missed=2))
    detector.detect(road())
    empty = np.full((540, 960, 3), 60, np.uint8)
    assert detector.detect(empty).left and detector.detect(empty).left
    assert detector.detect(empty).left is None


def test_horizontal_and_vertical_segments_are_ignored():
    assert split_sides([(0, 400, 900, 402), (300, 300, 300, 500)], 960, Settings()) == ([], [])


def test_fit_line_goes_through_the_segment():
    line = fit_line([(100, 500, 300, 300)])
    assert x_at(line, 500) == pytest.approx(100) and x_at(line, 300) == pytest.approx(300)


def test_draw_does_not_change_the_input():
    detector, frame = LaneDetector(), road()
    before = frame.copy()
    output = detector.draw(frame, detector.detect(frame))
    assert np.array_equal(frame, before) and not np.array_equal(output, before)


def test_result_without_lanes_is_safe():
    assert LaneResult(None, None, 960, 540).offset_ratio is None
