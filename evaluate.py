"""Do sai so dem (MAE) va toc do xu ly tren cac video da dem tay so rep.

Chay bo mau:        python evaluate.py
Chay bo tu quay:    python evaluate.py --labels duong_dan/labels.csv
Doi mo hinh:        python evaluate.py --model pose_landmarker_lite.task

File labels.csv co 3 cot: file (tinh tu thu muc chua labels.csv), exercise (pushup, squat, jack,
highknee hoac situp), reps (so rep that, dem bang mat).
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp

import exercise_counter as ec


DEFAULT_LABELS = ec.DEFAULT_VIDEO_DIR / "labels.csv"
EXERCISES = tuple(ec.EXERCISES)


@dataclass
class Result:
    counts: dict         # {"squat": so rep, "pushup": so rep, ...}
    frames: int
    ms_per_frame: float  # chay mo hinh + dem, khong tinh giai ma video va ve hinh


def read_labels(path):
    """Doc labels.csv thanh danh sach (duong dan video, bai tap, so rep that)."""
    labels = []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            try:
                video, exercise, reps = path.parent / row["file"].strip(), row["exercise"].strip(), int(row["reps"])
            except (KeyError, AttributeError, TypeError, ValueError):
                raise ValueError(f"{path}, line {line}: need columns file,exercise,reps") from None
            if exercise not in EXERCISES:
                raise ValueError(f"{path}, line {line}: exercise must be one of {', '.join(EXERCISES)}")
            if not video.is_file():
                raise ValueError(f"{path}, line {line}: video not found: {video}")
            labels.append((video, exercise, reps))
    if not labels:
        raise ValueError(f"{path}: no videos listed")
    return labels


def count_video(video, model=ec.DEFAULT_MODEL):
    """Dem rep cua mot video, khong mo cua so; thoi gian lay theo so khung hinh nhu che do --video."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 1.0 <= fps <= 240.0:
        fps = 30.0
    analyzer, frames, busy = ec.ExerciseAnalyzer(), 0, 0.0
    try:
        with ec.create_landmarker(model) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                start = time.perf_counter()
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, round(frames * 1000 / fps))
                height, width = frame.shape[:2]
                analyzer.update(result, width, height, frames / fps)
                busy += time.perf_counter() - start
                frames += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"Cannot read video: {video}")
    return Result(analyzer.counts(), frames, busy * 1000 / frames)


def main():
    parser = argparse.ArgumentParser(description="Measure counting error (MAE) and speed on labelled videos")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="CSV with columns file,exercise,reps")
    parser.add_argument("--model", type=Path, default=ec.DEFAULT_MODEL, help="MediaPipe .task model path")
    args = parser.parse_args()

    try:
        labels = read_labels(args.labels)
        ec.ensure_model(args.model)
        errors, frames, busy_ms = {name: [] for name in EXERCISES}, 0, 0.0
        print(f"{'Video':<32}{'Exercise':<10}{'True':>5}{'Count':>7}{'Error':>7}{'Other':>7}{'ms/frame':>10}")
        for video, exercise, reps in labels:
            result = count_video(video, args.model)
            count = result.counts[exercise]
            other = sum(result.counts.values()) - count
            errors[exercise].append(abs(count - reps))
            frames += result.frames
            busy_ms += result.ms_per_frame * result.frames
            print(f"{video.name:<32}{exercise:<10}{reps:>5}{count:>7}{count - reps:>+7}{other:>7}"
                  f"{result.ms_per_frame:>10.1f}", flush=True)
    except (OSError, ValueError) as exc:
        sys.exit(f"Error: {exc}")

    print()
    for exercise, values in errors.items():
        if values:
            print(f"MAE {exercise}: {sum(values) / len(values):.2f} rep/video ({len(values)} videos)")
    print(f"Speed: {busy_ms / frames:.1f} ms/frame = {1000 * frames / busy_ms:.0f} FPS "
          "(model + counting; video decoding and drawing not included)")


if __name__ == "__main__":
    main()
