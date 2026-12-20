"""Nhan dien va dem 5 dong tac tap qua webcam hoac file video bang MediaPipe Pose Landmarker.

Dong tac:     push-up, squat, nhay dang tay chan, nang cao dui, gap bung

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
LEGS = [25, 26, 27, 28, 29, 30, 31, 32]        # tu goi den mui chan, xen ke trai - phai
OTHER_LEGS = [26, 25, 28, 27, 30, 29, 32, 31]  # cung cac diem do nhung cua chan ben kia

EXERCISES = {  # khoa dung trong code va labels.csv: (ten khi dem, nhan khi dang tap)
    "pushup": ("Push-ups", "PUSH-UP"),
    "squat": ("Squats", "SQUAT"),
    "jack": ("Jumping jacks", "JUMPING JACK"),
    "highknee": ("High knees", "HIGH KNEES"),
    "situp": ("Sit-ups", "SIT-UP"),
}
POSTURES = {  # tu the: (nhan khi chua tap, cac dong tac duoc dem trong tu the do)
    "UPRIGHT": ("STANDING - READY", ("squat", "jack", "highknee")),
    "PLANK": ("PLANK - READY", ("pushup",)),
    "FLOOR": ("ON FLOOR - READY", ("situp",)),
    "UNKNOWN": ("NEED FULL BODY", ()),
}

KNEE_TOP, KNEE_BOTTOM = 160.0, 110.0
ELBOW_TOP, ELBOW_BOTTOM = 155.0, 100.0
SQUAT_FULL_DROP = 0.35
PUSHUP_FULL_DROP = 0.45
JACK_ARMS = (-0.35, 0.25)   # co tay cao hon vai bao nhieu met: tu luc buong den luc gio qua dau
JACK_LEGS = (0.30, 0.60)    # hai co chan cach nhau bao nhieu met theo chieu ngang
THIGH_LIFT = (0.10, 0.50)   # dui nang len: 0 = thong xuong, 1 = nam ngang (chenh lech giua 2 chan)
FOOT_LIFT = (0.05, 0.25)    # ban chan nhac cao hon chan kia bao nhieu met
SITUP_TOP, SITUP_BOTTOM = 70.0, 25.0
REP_TOP, REP_START, REP_BOTTOM = 0.20, 0.35, 0.75
SWAP_SPEED = 4.0            # ca hai chan nhanh hon muc nay (met/giay) thi xet xem co bi doi nham trai/phai
MIN_REP_SECONDS = 0.4
MIN_FAST_REP_SECONDS = 0.12  # rieng nhay dang tay chan va nang cao dui, von nhanh hon han
MIN_REST_SECONDS = 0.15     # cung mot chan ma nghi ngan hon muc nay thi la mot lan nang bi nhieu cat doi
PLANK_ENTER, PLANK_EXIT = 0.50, 0.30
FLOOR_ENTER, FLOOR_EXIT = 0.50, 0.30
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
        value = max(value, 0.01)
        if self.top is None:
            self.top = value
        else:
            self.top *= 1.0 - self.DECAY_PER_SECOND * (t - self.time)
            self.top = max(self.top, value)
        self.time = t
        return 1.0 - value / self.top


class RepCounter:
    """May trang thai dem 1 rep: TOP -> DOWN -> BOTTOM -> TOP."""

    def __init__(self, min_seconds=MIN_REP_SECONDS, min_rest=0.0):
        self.min_seconds, self.min_rest = min_seconds, min_rest
        self.count = 0
        self.last_rep_time = self.partial_time = self.end_time = -1e9
        self.start_time = 0.0
        self.restart()

    def restart(self):
        self.state, self.progress = "WAIT_TOP", 0.0

    def update(self, progress, t):
        self.progress = progress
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
            rested = self.start_time - self.end_time >= self.min_rest
            self.end_time = t
            if rested and t - self.start_time >= self.min_seconds:
                self.count += 1
                self.last_rep_time = t

    def in_rep(self):
        return self.state in ("DOWN", "BOTTOM")

    def is_active(self, t):
        return self.in_rep() or t - self.last_rep_time < ACTIVE_LABEL_SECONDS


class TwoSideCounter:
    """Dem rieng tung chan (nang cao dui): so rep la tong cua hai ben."""

    def __init__(self, min_seconds, min_rest):
        self.sides = RepCounter(min_seconds, min_rest), RepCounter(min_seconds, min_rest)

    def restart(self):
        for side in self.sides:
            side.restart()

    def update(self, progress, t):
        for side, value in zip(self.sides, progress):
            side.update(value, t)

    def in_rep(self):
        return any(side.in_rep() for side in self.sides)

    def is_active(self, t):
        return any(side.is_active(t) for side in self.sides)

    @property
    def count(self):
        return sum(side.count for side in self.sides)

    @property
    def last_rep_time(self):
        return max(side.last_rep_time for side in self.sides)

    @property
    def progress(self):
        return max(side.progress for side in self.sides)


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
    floor_score: float   # 0..1: muc do giong dang nam ngua / ngoi tren san, co goi
    jack: float          # 0..1: 0 = khep chan buong tay, 1 = dang chan gio tay qua dau
    thighs: tuple        # (trai, phai), moi ben 0..1: muc nang dui cua chan do
    hip_height: float    # khoang cach doc chan tru - hong (met, da bu khoang cach toi camera)
    arm_gap: float       # khoang cach doc co tay - vai (met, da bu khoang cach toi camera)
    knees_visible: bool
    legs_visible: bool   # thay ca goi lan co chan cua it nhat mot ben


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


def legs_swapped(raw, last_raw, smooth, dt):
    """MediaPipe doi nham chan trai/phai: hai chan nhay xa trong 1 khung hinh, ma doi cheo lai thi khop hon han."""
    def distance(points, previous):
        return np.linalg.norm(points[:, :2] - previous[LEGS, :2], axis=1).mean()
    jumped = distance(raw[LEGS], last_raw) > SWAP_SPEED * dt * pixels_per_meter(raw[:, :2], raw[:, 2:])
    return jumped and distance(raw[OTHER_LEGS], smooth) < 0.5 * distance(raw[LEGS], smooth)


def pixels_per_meter(image, world):
    """Nguoi trong anh lon bao nhieu pixel moi met; lai gan camera thi tang, ra xa thi giam."""
    body_px, body_m = image[L_SHOULDER:], world[L_SHOULDER:, :2]
    spread_px = np.linalg.norm(body_px - body_px.mean(axis=0))
    spread_m = np.linalg.norm(body_m - body_m.mean(axis=0))
    return max(spread_px / (spread_m + 1e-6), 1e-6)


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

    knees = [vis[knee_id] >= 0.35 and image[knee_id][1] < frame_height for knee_id in (L_KNEE, R_KNEE)]
    ankles = [vis[ankle_id] >= 0.35 for ankle_id in (L_ANKLE, R_ANKLE)]
    legs_visible = any(knee_ok and ankle_ok for knee_ok, ankle_ok in zip(knees, ankles))
    unit = pixels_per_meter(image, world)

    # Do cao cua tung diem so voi hong (met, so duong = cao hon hong), tron 2D/3D theo huong nhin.
    level = side_weight * (hip_y - image[:, 1]) / unit - (1.0 - side_weight) * world[:, 1]
    knees_above_hip = ramp(min(level[L_KNEE], level[R_KNEE]), 0.0, 0.15)
    hip_near_floor = ramp(-min(level[L_ANKLE], level[R_ANKLE]), 0.30, 0.15)
    floor_score = knees_above_hip * hip_near_floor

    arms_up = min(level[L_WRIST] - level[L_SHOULDER], level[R_WRIST] - level[R_SHOULDER])
    legs_apart = abs(np.dot(world[R_ANKLE] - world[L_ANKLE], across)) / (np.linalg.norm(across) + 1e-6)
    jack = (ramp(arms_up, *JACK_ARMS) + ramp(legs_apart, *JACK_LEGS)) / 2.0

    left_thigh, right_thigh = (
        1.0 - (level[hip_id] - level[knee_id]) / (np.linalg.norm(world[hip_id] - world[knee_id]) + 1e-6)
        for hip_id, knee_id in ((L_HIP, L_KNEE), (R_HIP, R_KNEE))
    )
    thigh_gap, foot_gap = left_thigh - right_thigh, level[L_ANKLE] - level[R_ANKLE]
    thighs = (min(ramp(thigh_gap, *THIGH_LIFT), ramp(foot_gap, *FOOT_LIFT)),
              min(ramp(-thigh_gap, *THIGH_LIFT), ramp(-foot_gap, *FOOT_LIFT)))

    return Metrics(yaw, side_weight, knee, elbow, torso, plank_score, floor_score, jack, thighs,
                   float((foot_y - hip_y) / unit), float((hand_y - shoulder_y) / unit), any(knees), legs_visible)


class ExerciseAnalyzer:
    """Nhan ket qua MediaPipe tung khung hinh, cap nhat tu the, dong tac va so rep."""

    def __init__(self):
        self.filter = OneEuroFilter()
        self.hip_top, self.arm_top = TopTracker(), TopTracker()
        self.pose = self.metrics = self.last_raw = None
        self.plank_avg = self.floor_avg = None
        self.posture = "UNKNOWN"
        self.last_seen = 0.0
        self.tracking_lost = False
        self.reset_counts()

    def reset_counts(self):
        self.counters = {name: RepCounter() for name in EXERCISES}
        self.counters["jack"] = RepCounter(MIN_FAST_REP_SECONDS)
        self.counters["highknee"] = TwoSideCounter(MIN_FAST_REP_SECONDS, MIN_REST_SECONDS)

    def counts(self):
        return {name: counter.count for name, counter in self.counters.items()}

    def summary(self):
        return " | ".join(f"{EXERCISES[name][0]}: {count}" for name, count in self.counts().items())

    def current(self, t):
        """Dong tac dang tap (hoac vua tap xong) trong tu the hien tai; None neu chua tap gi."""
        active = [name for name in POSTURES[self.posture][1] if self.counters[name].is_active(t)]
        return max(active, default=None,
                   key=lambda name: (self.counters[name].last_rep_time, self.counters[name].progress))

    def progress(self, t):
        names = [self.current(t)] if self.current(t) else POSTURES[self.posture][1]
        return max((self.counters[name].progress for name in names), default=0.0)

    def _extract_pose(self, result, width, height, t):
        raw = np.array(
            [[p.x * width / height, p.y, w.x, w.y, w.z]
             for p, w in zip(result.pose_landmarks[0], result.pose_world_landmarks[0])]
        )
        vis = np.array([min(p.visibility, p.presence) for p in result.pose_landmarks[0]])
        if self.last_raw is not None and legs_swapped(raw, self.last_raw, self.filter.value, t - self.filter.time):
            raw[LEGS], vis[LEGS] = raw[OTHER_LEGS], vis[OTHER_LEGS]
        self.last_raw = raw
        smooth = self.filter(raw, t)
        return Pose(smooth[:, :2] * height, smooth[:, 2:].copy(), vis)

    def _update_posture(self, metrics, dt):
        if self.plank_avg is None:
            self.plank_avg, self.floor_avg = metrics.plank_score, metrics.floor_score
        else:
            alpha = 1.0 - np.exp(-dt / POSTURE_TAU_SECONDS)
            self.plank_avg += alpha * (metrics.plank_score - self.plank_avg)
            self.floor_avg += alpha * (metrics.floor_score - self.floor_avg)

        previous = self.posture
        if self.floor_avg >= (FLOOR_EXIT if previous == "FLOOR" else FLOOR_ENTER):
            self.posture = "FLOOR"
        elif self.plank_avg >= PLANK_ENTER:
            self.posture = "PLANK"
        elif self.plank_avg <= PLANK_EXIT or previous != "PLANK":
            # Dang tap do ma co chan ra khoi khung: con thay goi thi van cho hoan tat rep do.
            in_rep = self.counters["squat"].in_rep() or self.counters["highknee"].in_rep()
            finishing_rep = previous == "UPRIGHT" and in_rep and metrics.knees_visible
            self.posture = "UPRIGHT" if metrics.legs_visible or finishing_rep else "UNKNOWN"
        if self.posture != previous:
            for counter in self.counters.values():
                counter.restart()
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
            by_angle = min(by_angle, by_drop + 0.5)  # gap goi ma hong khong ha (nang dui) thi khong phai squat
            progress = {"squat": angle_weight * by_angle + (1.0 - angle_weight) * by_drop,
                        "jack": metrics.jack, "highknee": metrics.thighs}
        elif self.posture == "PLANK":
            by_angle = ramp(metrics.elbow, ELBOW_TOP, ELBOW_BOTTOM)
            by_drop = ramp(self.arm_top.drop_ratio(metrics.arm_gap, t), 0.0, PUSHUP_FULL_DROP)
            progress = {"pushup": angle_weight * by_angle + (1.0 - angle_weight) * by_drop}
        elif self.posture == "FLOOR":
            progress = {"situp": ramp(metrics.torso, SITUP_TOP, SITUP_BOTTOM)}
        else:
            return
        for name, value in progress.items():
            self.counters[name].update(value, t)
        if self.posture == "UPRIGHT" and max(metrics.thighs) >= REP_BOTTOM:
            self.counters["squat"].restart()  # dang nhac mot chan len thi khong phai squat

    def update(self, result, width, height, t):
        if not result.pose_landmarks:
            self.tracking_lost = True
            if t - self.last_seen > HOLD_SECONDS:
                self.pose = self.metrics = self.last_raw = self.plank_avg = self.floor_avg = None
                self.posture = "UNKNOWN"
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
        name = self.current(t)
        if name:
            return EXERCISES[name][1], (0, 255, 0)
        return POSTURES[self.posture][0], (0, 165, 255) if self.posture == "UNKNOWN" else (0, 220, 255)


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
    panel_w, panel_h = int(390 * size), int(330 * size)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def text(content, row, scale=0.65, color=(255, 255, 255), weight=2, column=14):
        origin = (int(column * size), int(row * size))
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
    current, progress = analyzer.current(t), analyzer.progress(t)
    for row, (name, count) in enumerate(analyzer.counts().items()):
        color = (0, 255, 0) if name == current else (0, 255, 255)
        text(EXERCISES[name][0], 112 + 28 * row, 0.75, color)
        text(str(count), 112 + 28 * row, 0.75, color, column=250)
    text(f"Knee {knee}  Elbow {elbow}  Torso {torso}", 254)
    text(f"Progress: {progress * 100:3.0f}%", 280)
    bar_left, bar_top = int(190 * size), int(264 * size)
    bar_right, bar_bottom = int(375 * size), int(282 * size)
    bar_fill = bar_left + int((bar_right - bar_left) * progress)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_fill, bar_bottom), (0, 255, 0), -1)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), (255, 255, 255), max(1, round(size)))
    text(f"FPS: {fps:.1f}", 304)

    shallow = [analyzer.counters[name].partial_time for name in ("squat", "pushup", "situp") if current in (name, None)]
    if analyzer.tracking_lost and analyzer.pose is not None:
        text("Tracking lost - holding last pose", 324, 0.55, (0, 165, 255))
    elif shallow and t - max(shallow) < 1.5:
        text("Not deep enough - rep not counted", 324, 0.55, (0, 165, 255))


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
    parser = argparse.ArgumentParser(description="Exercise recognition and rep counting with MediaPipe")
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
        window = "Exercise counter | R: reset | Q: quit"
    else:
        window = "Exercise counter (video) | Space: pause | R: replay | Q: quit"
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
                        print(f"End of video. {analyzer.summary()} - press R to replay or Q to quit.")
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

    print(analyzer.summary())


if __name__ == "__main__":
    main()
