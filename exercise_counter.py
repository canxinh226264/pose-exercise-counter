"""Nhan dien va dem push-up / squat qua webcam hoac file video bang MediaPipe Pose Landmarker.

Chay webcam:  python exercise_counter.py
Chay video:   python exercise_counter.py --video duong_dan.mp4   (bo trong duong dan = chon file)
Phim:         Q hoac ESC = thoat | R = dat lai bo dem (video: phat lai tu dau) | Space = tam dung video
Giai thich chi tiet tung dong: xem README.md
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
DEFAULT_MODEL = Path(__file__).resolve().with_name("pose_landmarker_full.task")
DEFAULT_VIDEO_DIR = Path(__file__).resolve().with_name("test_videos")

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
LEFT_POINTS = {1, 2, 3, 7, 9, *range(11, 33, 2)}
RIGHT_POINTS = {4, 5, 6, 8, 10, *range(12, 33, 2)}

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

ELBOW_JOINTS = [(L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)]
KNEE_JOINTS = [(L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)]
HIP_JOINTS = [(L_SHOULDER, L_HIP, L_KNEE), (R_SHOULDER, R_HIP, R_KNEE)]

KNEE_TOP, KNEE_BOTTOM = 160.0, 110.0
ELBOW_TOP, ELBOW_BOTTOM = 155.0, 100.0
SQUAT_FULL_DROP = 0.35
PUSHUP_FULL_DROP = 0.45
REP_TOP, REP_START, REP_BOTTOM = 0.20, 0.35, 0.75
MIN_REP_SECONDS = 0.4
PLANK_ENTER, PLANK_EXIT = 0.50, 0.30
POSTURE_TAU_SECONDS = 0.25
HOLD_SECONDS = 1.5
ACTIVE_LABEL_SECONDS = 3.0


def ramp(value, start, end):
    """Doi value sang 0..1 tuyen tinh: start -> 0, end -> 1 (start co the lon hon end)."""
    return float(np.clip((value - start) / (end - start), 0.0, 1.0))


def joint_angle(a, b, c):
    """Goc ABC tai dinh b, don vi do; dung duoc cho ca diem 2D va 3D."""
    u, v = a - b, c - b
    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


class OneEuroFilter:
    """Loc nhieu thich nghi: dung yen thi loc manh, chuyen dong nhanh thi it tre."""

    def __init__(self, min_cutoff=1.5, beta=4.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.value, self.speed, self.time = None, None, None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, raw, t):
        if self.value is None:
            self.value, self.speed, self.time = raw.copy(), np.zeros_like(raw), t
            return self.value
        dt = max(t - self.time, 1e-3)
        speed = (raw - self.value) / dt
        self.speed += self._alpha(self.d_cutoff, dt) * (speed - self.speed)
        cutoff = self.min_cutoff + self.beta * np.abs(self.speed)
        self.value += self._alpha(cutoff, dt) * (raw - self.value)
        self.time = t
        return self.value


class TopTracker:
    """Nho gia tri lon nhat gan day (vi tri 'dinh'), giam cham de thich nghi khi nguoi di chuyen."""

    DECAY_PER_SECOND = 0.02

    def __init__(self):
        self.reset()

    def reset(self):
        self.top, self.time = None, None

    def drop_ratio(self, value, t):
        """Tra ve ty le da tut xuong so voi dinh: 0 = o dinh, 0.3 = thap hon dinh 30%."""
        value = max(value, 1.0)
        if self.top is None:
            self.top = value
        else:
            self.top *= 1.0 - self.DECAY_PER_SECOND * (t - self.time)
            self.top = max(self.top, value)
        self.time = t
        return 1.0 - value / self.top


class RepCounter:
    """May trang thai dem 1 rep: TOP -> DOWN -> BOTTOM -> TOP."""

    def __init__(self):
        self.count = 0
        self.last_rep_time = self.partial_time = -1e9
        self.start_time = 0.0
        self.restart()

    def restart(self):
        self.state = "WAIT_TOP"

    def update(self, progress, t):
        if self.state == "WAIT_TOP":
            if progress <= REP_TOP:
                self.state = "TOP"
        elif self.state == "TOP":
            if progress >= REP_START:
                self.state, self.start_time = "DOWN", t
        elif self.state == "DOWN":
            if progress >= REP_BOTTOM:
                self.state = "BOTTOM"
            elif progress <= REP_TOP:
                self.state, self.partial_time = "TOP", t
        elif self.state == "BOTTOM" and progress <= REP_TOP:
            self.state = "TOP"
            if t - self.start_time >= MIN_REP_SECONDS:
                self.count += 1
                self.last_rep_time = t

    def is_active(self, t):
        return self.state in ("DOWN", "BOTTOM") or t - self.last_rep_time < ACTIVE_LABEL_SECONDS


@dataclass
class Pose:
    image: np.ndarray  # 33x2: toa do pixel (x, y) tren khung hinh
    world: np.ndarray  # 33x3: toa do 3D theo met (x, y, z), goc o giua hong
    vis: np.ndarray    # 33: do tin cay cua tung diem (0..1)


@dataclass
class Metrics:
    yaw: float           # 0 = chinh dien, 90 = nghieng ngang
    side_weight: float   # trong so cua goc 2D: 0 = chinh dien, 1 = nghieng ngang
    knee: float
    elbow: float
    torso: float         # do nghieng than: 0 = dung thang, 90 = nam ngang
    plank_score: float   # 0..1: muc do giong tu the chong day
    hip_height: float    # khoang cach doc co chan - hong (pixel)
    arm_gap: float       # khoang cach doc co tay - vai (pixel)
    legs_visible: bool


def mean_point(points, a, b):
    return (points[a] + points[b]) / 2.0


def fused_angle(pose, side_weight, joints):
    """Goc khop tron 2D/3D theo huong nhin, roi lay trung binh 2 ben theo do tin cay."""
    angles, weights = [], []
    for a, b, c in joints:
        angle_2d = joint_angle(pose.image[a], pose.image[b], pose.image[c])
        angle_3d = joint_angle(pose.world[a], pose.world[b], pose.world[c])
        angles.append(side_weight * angle_2d + (1.0 - side_weight) * angle_3d)
        weights.append(min(pose.vis[a], pose.vis[b], pose.vis[c]) ** 2 + 1e-3)
    return float(np.average(angles, weights=weights))


def compute_metrics(pose, frame_height):
    image, world, vis = pose.image, pose.world, pose.vis

    across = (world[R_SHOULDER] - world[L_SHOULDER]) + (world[R_HIP] - world[L_HIP])
    yaw = float(np.degrees(np.arctan2(abs(across[2]), abs(across[0]) + 1e-6)))
    side_weight = ramp(yaw, 30.0, 60.0)

    knee = fused_angle(pose, side_weight, KNEE_JOINTS)
    elbow = fused_angle(pose, side_weight, ELBOW_JOINTS)
    hip = fused_angle(pose, side_weight, HIP_JOINTS)

    torso_3d = mean_point(world, L_SHOULDER, R_SHOULDER) - mean_point(world, L_HIP, R_HIP)
    torso_2d = mean_point(image, L_SHOULDER, R_SHOULDER) - mean_point(image, L_HIP, R_HIP)
    tilt_3d = np.degrees(np.arccos(np.clip(abs(torso_3d[1]) / (np.linalg.norm(torso_3d) + 1e-6), 0.0, 1.0)))
    tilt_2d = np.degrees(np.arctan2(abs(torso_2d[0]), abs(torso_2d[1]) + 1e-6))
    torso = float(side_weight * tilt_2d + (1.0 - side_weight) * tilt_3d)

    ankle_y = (image[L_ANKLE][1] + image[R_ANKLE][1]) / 2.0
    hip_y = (image[L_HIP][1] + image[R_HIP][1]) / 2.0
    shoulder_y = (image[L_SHOULDER][1] + image[R_SHOULDER][1]) / 2.0
    hand_y = (image[L_WRIST][1] + image[R_WRIST][1]) / 2.0
    foot_y = max(image[L_ANKLE][1], image[R_ANKLE][1])
    shoulder_px = max(np.linalg.norm(image[R_SHOULDER] - image[L_SHOULDER]), 1.0)
    scale = max(shoulder_px, np.linalg.norm(torso_2d))

    torso_flat = ramp(torso, 45.0, 65.0)
    hands_on_floor = ramp((foot_y - hand_y) / scale, 0.6, 0.25)
    body_flat = ramp((ankle_y - shoulder_y) / shoulder_px, 2.2, 1.4) * (1.0 - side_weight)
    body_line = ramp(hip, 100.0, 130.0)
    plank_score = (0.40 * torso_flat + 0.25 * hands_on_floor + 0.35 * body_flat) * (0.4 + 0.6 * body_line)

    legs_visible = any(
        min(vis[knee_id], vis[ankle_id]) >= 0.35 and image[knee_id][1] < frame_height
        for knee_id, ankle_id in ((L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE))
    )
    return Metrics(yaw, side_weight, knee, elbow, torso, plank_score,
                   float(ankle_y - hip_y), float(hand_y - shoulder_y), legs_visible)


class ExerciseAnalyzer:
    """Nhan ket qua MediaPipe tung khung hinh, cap nhat tu the, dong tac va so rep."""

    def __init__(self):
        self.filter = OneEuroFilter()
        self.squat, self.pushup = RepCounter(), RepCounter()
        self.hip_top, self.arm_top = TopTracker(), TopTracker()
        self.pose = self.metrics = None
        self.plank_avg = None
        self.posture = "UNKNOWN"
        self.progress = 0.0
        self.last_seen = 0.0
        self.tracking_lost = False

    def reset_counts(self):
        self.squat, self.pushup = RepCounter(), RepCounter()

    def _extract_pose(self, result, width, height, t):
        raw = np.array(
            [[p.x * width / height, p.y, w.x, w.y, w.z]
             for p, w in zip(result.pose_landmarks[0], result.pose_world_landmarks[0])]
        )
        smooth = self.filter(raw, t)
        vis = np.array([min(p.visibility, p.presence) for p in result.pose_landmarks[0]])
        return Pose(smooth[:, :2] * height, smooth[:, 2:].copy(), vis)

    def _update_posture(self, metrics, dt):
        if self.plank_avg is None:
            self.plank_avg = metrics.plank_score
        else:
            alpha = 1.0 - np.exp(-dt / POSTURE_TAU_SECONDS)
            self.plank_avg += alpha * (metrics.plank_score - self.plank_avg)

        previous = self.posture
        if self.plank_avg >= PLANK_ENTER:
            self.posture = "PLANK"
        elif self.plank_avg <= PLANK_EXIT or previous != "PLANK":
            self.posture = "UPRIGHT" if metrics.legs_visible else "UNKNOWN"
        if self.posture != previous:
            self.squat.restart()
            self.pushup.restart()
            self.hip_top.reset()
            self.arm_top.reset()

    def _update_reps(self, metrics, t):
        angle_weight = 0.5 + 0.3 * metrics.side_weight
        if self.posture == "UPRIGHT" and metrics.plank_score > PLANK_EXIT:
            return
        if self.posture == "PLANK" and metrics.plank_score < PLANK_EXIT:
            return
        if self.posture == "UPRIGHT":
            by_angle = ramp(metrics.knee, KNEE_TOP, KNEE_BOTTOM)
            by_drop = ramp(self.hip_top.drop_ratio(metrics.hip_height, t), 0.0, SQUAT_FULL_DROP)
            counter = self.squat
        elif self.posture == "PLANK":
            by_angle = ramp(metrics.elbow, ELBOW_TOP, ELBOW_BOTTOM)
            by_drop = ramp(self.arm_top.drop_ratio(metrics.arm_gap, t), 0.0, PUSHUP_FULL_DROP)
            counter = self.pushup
        else:
            self.progress = 0.0
            return
        self.progress = angle_weight * by_angle + (1.0 - angle_weight) * by_drop
        counter.update(self.progress, t)

    def update(self, result, width, height, t):
        if not result.pose_landmarks:
            self.tracking_lost = True
            if t - self.last_seen > HOLD_SECONDS:
                self.pose = self.metrics = self.plank_avg = None
                self.posture = "UNKNOWN"
                self.progress = 0.0
                self.filter.reset()
            return
        dt = t - self.last_seen
        self.tracking_lost = False
        self.last_seen = t
        self.pose = self._extract_pose(result, width, height, t)
        self.metrics = compute_metrics(self.pose, height)
        self._update_posture(self.metrics, dt)
        self._update_reps(self.metrics, t)

    def label(self, t):
        if self.pose is None:
            return "NO PERSON", (0, 0, 255)
        if self.posture == "PLANK":
            if self.pushup.is_active(t):
                return "PUSH-UP", (0, 255, 0)
            return "PLANK - READY", (0, 220, 255)
        if self.posture == "UPRIGHT":
            if self.squat.is_active(t):
                return "SQUAT", (0, 255, 0)
            return "STANDING - READY", (0, 220, 255)
        return "NEED FULL BODY", (0, 165, 255)


def draw_skeleton(frame, pose):
    """Ve DU 33 diem va 35 duong noi; diem tin cay thap chi mo di, khong bao gio bi an."""
    size = max(1, round(ui_scale(frame)))
    points = [(int(x), int(y)) for x, y in pose.image]

    def shade(color, confidence):
        return color if confidence >= 0.5 else tuple(int(c * 0.55) for c in color)

    for a, b in CONNECTIONS:
        if a in LEFT_POINTS and b in LEFT_POINTS:
            color = (0, 140, 255)
        elif a in RIGHT_POINTS and b in RIGHT_POINTS:
            color = (255, 180, 0)
        else:
            color = (255, 255, 255)
        confidence = min(pose.vis[a], pose.vis[b])
        thickness = 3 * size if confidence >= 0.5 else 2 * size
        cv2.line(frame, points[a], points[b], shade(color, confidence), thickness, cv2.LINE_AA)

    for index, point in enumerate(points):
        cv2.circle(frame, point, 4 * size, shade((0, 0, 255), pose.vis[index]), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 4 * size, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, analyzer, fps, t):
    """Ve bang thong tin: dong tac, huong nhin, so rep, goc khop va thanh tien trinh."""
    size = ui_scale(frame)
    panel_w, panel_h = int(390 * size), int(290 * size)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def text(content, row, scale=0.65, color=(255, 255, 255), weight=2):
        origin = (int(14 * size), int(row * size))
        cv2.putText(frame, content, origin, cv2.FONT_HERSHEY_SIMPLEX, scale * size, color,
                    max(1, round(weight * size)), cv2.LINE_AA)

    label, label_color = analyzer.label(t)
    metrics = analyzer.metrics
    if metrics is None:
        view, knee, elbow, torso = "-", "-", "-", "-"
    else:
        view = "FRONT" if metrics.yaw < 30 else "OBLIQUE" if metrics.yaw < 60 else "SIDE"
        view = f"{view} ({metrics.yaw:.0f} deg)"
        knee, elbow, torso = (f"{value:.0f}" for value in (metrics.knee, metrics.elbow, metrics.torso))

    text(label, 42, 1.05, label_color, 3)
    text(f"View: {view}", 78)
    text(f"Push-ups: {analyzer.pushup.count}", 118, 0.9, (0, 255, 255), 2)
    text(f"Squats:   {analyzer.squat.count}", 156, 0.9, (0, 255, 255), 2)
    text(f"Knee {knee}  Elbow {elbow}  Torso {torso}", 192)
    text(f"Progress: {analyzer.progress * 100:3.0f}%", 224)
    bar_left, bar_top = int(190 * size), int(208 * size)
    bar_right, bar_bottom = int(375 * size), int(226 * size)
    bar_fill = bar_left + int((bar_right - bar_left) * analyzer.progress)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_fill, bar_bottom), (0, 255, 0), -1)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), (255, 255, 255), max(1, round(size)))
    text(f"FPS: {fps:.1f}", 256)

    recent_partial = max(analyzer.squat.partial_time, analyzer.pushup.partial_time)
    if analyzer.tracking_lost and analyzer.pose is not None:
        text("Tracking lost - holding last pose", 282, 0.55, (0, 165, 255))
    elif t - recent_partial < 1.5:
        text("Not deep enough - rep not counted", 282, 0.55, (0, 165, 255))


def ui_scale(frame):
    """Ty le co chu / net ve theo kich thuoc anh; xet ca chieu ngang de video quay doc khong bi che kin."""
    height, width = frame.shape[:2]
    return min(height / 720.0, width / 960.0)


def draw_video_bar(frame, frame_index, total_frames, video_fps, paused, ended):
    """Che do video: ve thanh tien do o day khung hinh (thoi gian, trang thai, phim tat)."""
    height, width = frame.shape[:2]
    size = ui_scale(frame)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - int(40 * size)), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def clock(seconds):
        return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"

    if ended:
        status, color = "END - R: replay | Q: quit", (0, 220, 255)
    elif paused:
        status, color = "PAUSED - Space: resume", (0, 220, 255)
    else:
        status, color = "Space: pause | R: replay", (255, 255, 255)
    info = clock(frame_index / video_fps)
    if total_frames > 0:
        info += f" / {clock(total_frames / video_fps)}"

    font, scale, weight = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * size, max(1, round(2 * size))
    margin, text_y = int(14 * size), height - int(14 * size)
    info_w = cv2.getTextSize(info, font, scale, weight)[0][0]
    status_w = cv2.getTextSize(status, font, scale, weight)[0][0]
    cv2.putText(frame, info, (margin, text_y), font, scale, (255, 255, 255), weight, cv2.LINE_AA)
    cv2.putText(frame, status, (width - margin - status_w, text_y), font, scale, color, weight, cv2.LINE_AA)

    left, right = 2 * margin + info_w, width - 2 * margin - status_w
    if total_frames > 0 and right - left > 20:
        y, thickness = height - int(20 * size), max(2, round(4 * size))
        fill = left + int((right - left) * min(frame_index / total_frames, 1.0))
        cv2.line(frame, (left, y), (right, y), (110, 110, 110), thickness, cv2.LINE_AA)
        cv2.line(frame, (left, y), (fill, y), (0, 255, 0), thickness, cv2.LINE_AA)


def pick_video_file():
    """Mo hop thoai chon file video (khi chay --video ma khong ghi duong dan)."""
    import tkinter as tk
    from tkinter import filedialog

    folder = DEFAULT_VIDEO_DIR if DEFAULT_VIDEO_DIR.is_dir() else DEFAULT_VIDEO_DIR.parent
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Chon video de dem push-up / squat",
        initialdir=folder,
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.wmv"), ("All files", "*.*")],
    )
    root.destroy()
    return path or ""


def ensure_model(model_path):
    if model_path.is_file():
        return
    print(f"Downloading pose model to {model_path} ...")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(MODEL_URL, model_path)


def open_source(source):
    """Mo webcam (source la so) hoac file video (source la duong dan)."""
    if not source.isdigit():
        return cv2.VideoCapture(source), False
    capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(int(source))
    if not capture.isOpened():
        capture = cv2.VideoCapture(int(source))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture, True


def create_landmarker(model_path):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def main():
    parser = argparse.ArgumentParser(description="Push-up and squat recognition with MediaPipe")
    parser.add_argument("--source", default="0", help="Camera index (0, 1, ...) or video file path")
    parser.add_argument("--video", nargs="?", const="", metavar="PATH",
                        help="Video mode: analyze a video file instead of the webcam (no PATH = pick a file)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Video playback speed: 1 = real time, 2 = twice as fast, 0 = as fast as possible")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe .task model path")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror the webcam image")
    args = parser.parse_args()

    source = args.source
    if args.video is not None:
        source = args.video or pick_video_file()
        if not source:
            parser.error("No video selected")
    if not source.isdigit() and not Path(source).is_file():
        parser.error(f"Video not found: {source}")
    if args.speed < 0:
        parser.error("--speed must be 0 or greater")

    try:
        ensure_model(args.model)
    except OSError as exc:
        parser.error(f"Could not download model: {exc}. Download it manually and use --model PATH")

    capture, is_camera = open_source(source)
    if not capture.isOpened():
        parser.error(f"Cannot open source: {source}")
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    if not 1.0 <= video_fps <= 240.0:
        video_fps = 30.0
    total_frames = 0 if is_camera else max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
    frame_delay = 0.0 if is_camera or args.speed == 0 else 1.0 / (video_fps * args.speed)

    analyzer = ExerciseAnalyzer()
    if is_camera:
        window = "Push-up & Squat | R: reset | Q: quit"
    else:
        window = "Push-up & Squat (video) | Space: pause | R: replay | Q: quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    start_time = last_time = time.perf_counter()
    last_timestamp_ms = -1
    time_offset = 0.0  # moi lan phat lai video, cong them de timestamp gui MediaPipe van tang dan
    frame_index = 0
    fps = 0.0
    paused = ended = False
    shown = None  # khung hinh da ve gan nhat, giu lai tren man hinh khi tam dung hoac het video

    try:
        with create_landmarker(args.model) as landmarker:
            while True:
                loop_start = time.perf_counter()
                if not (paused or ended):
                    ok, frame = capture.read()
                    if not ok:
                        if is_camera or shown is None:
                            print("Camera disconnected." if is_camera else "Cannot read video.")
                            break
                        ended = True
                        print(f"End of video. Push-ups: {analyzer.pushup.count} | Squats: {analyzer.squat.count}"
                              " - press R to replay or Q to quit.")
                    else:
                        if is_camera and not args.no_mirror:
                            frame = cv2.flip(frame, 1)

                        now = time.perf_counter()
                        t = now - start_time if is_camera else frame_index / video_fps
                        timestamp_ms = max(int((t + time_offset) * 1000), last_timestamp_ms + 1)
                        last_timestamp_ms = timestamp_ms

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        result = landmarker.detect_for_video(image, timestamp_ms)

                        height, width = frame.shape[:2]
                        analyzer.update(result, width, height, t)

                        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
                        last_time = now
                        draw_hud(frame, analyzer, fps, t)
                        if analyzer.pose is not None:
                            draw_skeleton(frame, analyzer.pose)
                        frame_index += 1
                        shown = frame

                display = shown
                if not is_camera:
                    display = shown.copy()
                    draw_video_bar(display, frame_index, total_frames, video_fps, paused, ended)
                cv2.imshow(window, display)

                if paused or ended:
                    wait_ms = 30
                else:
                    wait_ms = max(1, round((frame_delay - (time.perf_counter() - loop_start)) * 1000))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("r") and is_camera:
                    analyzer.reset_counts()
                elif key == ord("r"):
                    capture.release()
                    capture, _ = open_source(source)
                    time_offset += frame_index / video_fps + 1.0
                    frame_index = 0
                    analyzer = ExerciseAnalyzer()
                    paused = ended = False
                    last_time = time.perf_counter()
                elif key == ord(" ") and not is_camera and not ended:
                    paused = not paused
                    last_time = time.perf_counter()
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"Push-ups: {analyzer.pushup.count} | Squats: {analyzer.squat.count}")


if __name__ == "__main__":
    main()
