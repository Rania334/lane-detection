"""Command line: python -m lane_detection --input road.mp4 --output lanes.mp4

Use --input 0 for the first webcam. Press q to stop a live preview.
"""
from __future__ import annotations

import argparse
import csv

import cv2

from .pipeline import LaneDetector


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="lane_detection", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="video file, or a camera number such as 0")
    p.add_argument("--output", help="annotated video")
    p.add_argument("--csv", help="per-frame lane offset")
    p.add_argument("--show", action="store_true", help="show a live window")
    args = p.parse_args(argv)
    if not (args.output or args.csv or args.show):
        p.error("choose at least one of --output, --csv or --show")
    return args


def main() -> None:
    args = parse_args()
    capture = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open input: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size) if args.output else None
    if writer is not None and not writer.isOpened():
        raise SystemExit(f"Cannot write output: {args.output}")

    detector, rows = LaneDetector(), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = detector.detect(frame)
        rows.append((len(rows), result.offset_px, result.offset_ratio))
        if writer is not None or args.show:
            annotated = detector.draw(frame, result)
            if writer is not None:
                writer.write(annotated)
            if args.show:
                cv2.imshow("Lane detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    capture.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(["frame", "offset_px", "offset_ratio"])
            out.writerows((i, "" if px is None else round(px, 1), "" if r is None else round(r, 4))
                          for i, px, r in rows)
    found = sum(px is not None for _, px, _ in rows)
    print(f"Both lanes found in {found} of {len(rows)} frames.")


if __name__ == "__main__":
    main()
