"""Play a video with live MediaPipe pose landmarks in an OpenCV window."""

import argparse
from pathlib import Path
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

# MediaPipe's official pose skeleton connections (landmark indices 0..32).
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24),
    (23, 24), (23, 25), (24, 26), (25, 27),
    (26, 28), (27, 29), (28, 30), (29, 31),
    (30, 32), (27, 31), (28, 32),
]


def draw_pose(frame, poses, min_visibility=0.5):
    height, width = frame.shape[:2]
    for landmarks in poses:
        coords = {}
        for idx, landmark in enumerate(landmarks):
            confidence = min(landmark.visibility, landmark.presence)
            if confidence < min_visibility:
                continue
            if not (0 <= landmark.x <= 1 and 0 <= landmark.y <= 1):
                continue
            coords[idx] = (int(landmark.x * (width - 1)), int(landmark.y * (height - 1)))

        for start, end in CONNECTIONS:
            if start in coords and end in coords:
                cv2.line(frame, coords[start], coords[end], (255, 255, 0), 3, cv2.LINE_AA)

        for point in coords.values():
            cv2.circle(frame, point, 4, (0, 0, 255), -1, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description="MediaPipe pose estimation for a video")
    parser.add_argument("--input", required=True, help="Input video file path")
    parser.add_argument("--model", default="pose_landmarker_full.task", help="MediaPipe .task model path")
    parser.add_argument("--visibility", type=float, default=0.5, help="Minimum landmark visibility (0..1)")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Video not found: {input_path}")
    if not 0 <= args.visibility <= 1:
        parser.error("--visibility must be between 0 and 1")

    if not model_path.is_file():
        print(f"Downloading pose model to {model_path} ...")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(MODEL_URL, model_path)
        except Exception as exc:
            parser.error(f"Could not download model: {exc}. Download the .task file manually and use --model PATH")

    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        parser.error(f"Cannot open video: {input_path}")

    fps = video.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240:
        fps = 30.0
        print("Input FPS unavailable; using 30 FPS")
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        video.release()
        parser.error("Invalid video dimensions")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    count = 0
    last_time = time.perf_counter()
    smoothed_fps = 0.0
    window_name = "MediaPipe Pose Estimation | Space: pause | Q: quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                frame_start = time.perf_counter()
                ok, frame = video.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(count * 1000 / fps))
                result = landmarker.detect_for_video(image, timestamp_ms)
                draw_pose(frame, result.pose_landmarks, args.visibility)

                now = time.perf_counter()
                current_fps = 1.0 / max(now - last_time, 1e-6)
                smoothed_fps = current_fps if count == 0 else 0.9 * smoothed_fps + 0.1 * current_fps
                last_time = now
                cv2.putText(frame, f"MediaPipe FPS: {smoothed_fps:.1f}", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)
                count += 1
                cv2.imshow(window_name, frame)
                frame_time_ms = (time.perf_counter() - frame_start) * 1000
                wait_ms = max(1, round(1000 / fps - frame_time_ms))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == 32:  # Space: freeze frame until Space is pressed again.
                    while True:
                        key = cv2.waitKey(50) & 0xFF
                        if key == 32:
                            last_time = time.perf_counter()
                            break
                        if key in (ord("q"), 27):
                            return
    finally:
        video.release()
        cv2.destroyAllWindows()

    print(f"Playback finished ({count} frames). No output file created.")


if __name__ == "__main__":
    main()