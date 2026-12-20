"""Kiem thu tu dong cho exercise_counter.py (chi can thu vien co san cua Python).

Chay tat ca:         python test_exercise_counter.py
Chi chay mot nhom:   python test_exercise_counter.py SimulationTest

Khung xuong 3D duoc mo phong bang toan, chieu qua camera phoi canh (gan to, xa nho), them nhieu
roi dua vao dung phan xu ly ma chuong trinh dung voi MediaPipe.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import evaluate
import exercise_counter as ec


WIDTH, HEIGHT, FOCAL = 1280, 720, 900.0
SHANK, THIGH, TORSO, UPPER_ARM, FOREARM = 0.43, 0.43, 0.50, 0.29, 0.27
ANKLE_HEIGHT = 0.08


# ---------- Khung xuong: truc (ngang, len, truoc) theo met, goc o giua hai ban chan ----------

def direction(degrees):
    """Vector don vi trong mat phang doc than: 0 = thang len, 90 = huong ra truoc."""
    angle = np.radians(degrees)
    return np.array([0.0, np.cos(angle), np.sin(angle)])


def build_body(ankle, knee, hip, shoulder, elbow, wrist, toe, head, spread):
    """Dung du 33 diem tu cac khop o giua than; spread = do rong nua nguoi cua tung khop."""
    points = np.zeros((33, 3))
    centers = {11: (shoulder, "shoulder"), 13: (elbow, "elbow"), 15: (wrist, "wrist"), 23: (hip, "hip"),
               25: (knee, "knee"), 27: (ankle, "ankle"), 29: (ankle - [0, 0.05, 0], "ankle"), 31: (toe, "ankle")}
    for index, (center, name) in centers.items():
        for side, sign in ((index, -1.0), (index + 1, 1.0)):
            points[side] = center + np.array([sign * spread[name], 0.0, 0.0])
    for index in (17, 19, 21):
        points[index], points[index + 1] = points[15] + [0, -0.03, 0.02], points[16] + [0, -0.03, 0.02]
    for index in range(11):
        points[index] = head + np.array([0.03 * ((index % 3) - 1), 0.02 * (index % 2), 0.0])
    return points


SPREAD = dict(shoulder=0.19, elbow=0.22, wrist=0.22, hip=0.12, knee=0.14, ankle=0.14)


def standing(depth=0.0, arms="down", bend=0.0):
    """Tu the dung / squat. depth: 0 = dung thang, 1 = squat sau. bend: goc cui than (do)."""
    ankle = np.array([0.0, ANKLE_HEIGHT, 0.0])
    knee = ankle + SHANK * direction(35 * depth)
    hip = knee + THIGH * direction(-85 * depth)
    lean = 40 * depth + bend
    shoulder = hip + TORSO * direction(lean)
    head = shoulder + 0.22 * direction(lean)
    arm = {"down": 180.0, "forward": 90.0, "up": 5.0}[arms]
    elbow = shoulder + UPPER_ARM * direction(arm)
    wrist = elbow + FOREARM * direction(arm)
    return build_body(ankle, knee, hip, shoulder, elbow, wrist, ankle + [0, -0.06, 0.15], head, SPREAD)


def pushup(depth=0.0, kneeling=False):
    """Tu the chong day. depth: 0 = duoi tay, 1 = nguc gan cham san."""
    arm = (UPPER_ARM + FOREARM - 0.01) * (1 - depth) + 0.22 * depth
    pivot_to_shoulder = THIGH + TORSO if kneeling else SHANK + THIGH + TORSO
    rise = np.degrees(np.arcsin((arm - ANKLE_HEIGHT) / pivot_to_shoulder))
    axis = direction(90 - rise)
    pivot = np.array([0.0, ANKLE_HEIGHT, 0.0])
    if kneeling:
        knee, ankle = pivot, pivot + SHANK * direction(-50)
    else:
        ankle, knee = pivot, pivot + SHANK * axis
    hip = knee + THIGH * axis
    shoulder = hip + TORSO * axis
    wrist = np.array([0.0, 0.0, shoulder[2]])
    # Khuyu nam tren duong trung truc cua vai - co tay, gap ra sau va ra ngoai.
    reach = np.linalg.norm(shoulder - wrist)
    along = (UPPER_ARM**2 - FOREARM**2 + reach**2) / (2 * reach)
    out = np.sqrt(max(UPPER_ARM**2 - along**2, 0.0))
    elbow = shoulder + [0.0, -along, -out * 0.7]
    spread = dict(SPREAD, shoulder=0.19, wrist=0.19, elbow=0.19 + out * 0.7)
    head = shoulder + 0.22 * axis
    return build_body(ankle, knee, hip, shoulder, elbow, wrist, ankle + [0, -0.06, 0.02], head, spread)


def jack(depth=0.0, arms=True, legs=True):
    """Nhay dang tay chan. depth: 0 = khep chan buong tay, 1 = dang chan gio tay qua dau."""
    leg, arm = np.radians(26 * depth * legs), np.radians(165 * depth * arms)
    sideways = lambda length, angle: length * np.sin(angle)
    ankle = np.array([0.0, ANKLE_HEIGHT, 0.0])
    knee = ankle + [0, SHANK * np.cos(leg), 0]
    hip = knee + [0, THIGH * np.cos(leg), 0]
    shoulder = hip + [0, TORSO, 0]
    elbow = shoulder - [0, UPPER_ARM * np.cos(arm), 0]
    wrist = elbow - [0, FOREARM * np.cos(arm), 0]
    spread = dict(shoulder=0.19, elbow=0.19 + sideways(UPPER_ARM, arm), wrist=0.19 + sideways(UPPER_ARM + FOREARM, arm),
                  hip=0.12, knee=0.12 + sideways(THIGH, leg), ankle=0.12 + sideways(THIGH + SHANK, leg))
    return build_body(ankle, knee, hip, shoulder, elbow, wrist, ankle + [0, -0.06, 0.15], shoulder + [0, 0.22, 0], spread)


def situp(depth=0.0, hands="head"):
    """Gap bung, goi co. depth: 0 = nam ngua, 1 = ngoi day."""
    hip, ankle = np.array([0.0, 0.10, 0.0]), np.array([0.0, ANKLE_HEIGHT, 0.50])
    knee = np.array([0.0, 0.10 + np.sqrt(THIGH**2 - 0.25**2), 0.25])
    lean = -88 + 98 * depth
    shoulder = hip + TORSO * direction(lean)
    head = shoulder + 0.22 * direction(lean)
    if hands == "head":
        elbow, wrist, spread = head, head + 0.02 * direction(lean), dict(SPREAD, elbow=0.38, wrist=0.12)
    else:  # hai tay duoi thang ve phia goi
        reach = (knee - shoulder) / np.linalg.norm(knee - shoulder)
        elbow, wrist, spread = shoulder + UPPER_ARM * reach, shoulder + (UPPER_ARM + FOREARM) * reach, SPREAD
    return build_body(ankle, knee, hip, shoulder, elbow, wrist, ankle + [0, -0.04, 0.12], head, spread)


def wave(phase):
    """0 -> 1 -> 0 muot, phase tu 0 den 1."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * phase)


# ---------- Kich ban: ham f(t) tra ve khung xuong; kem thoi luong va so rep dung ----------

REP_SECONDS = 2.5
ANKLES_HIDDEN = 0.32  # dich khung hinh xuong (theo chieu cao anh) de co chan nam ngoai anh


def cycles(pose, amount=1.0, reps=3, lead=1.0, period=REP_SECONDS):
    """Giu tu the dau, lap lai reps lan, roi giu tiep."""
    def at(t):
        phase = (t - lead) / period
        return pose(amount * wave(phase % 1.0)) if 0 <= phase < reps else pose(0.0)
    return at, 2 * lead + reps * period


STAND_TO_PUSHUP = [(0.0, standing()), (1.0, standing()), (2.2, standing(0.25, bend=105)), (3.4, pushup()), (4.4, pushup())]
STAND_TO_SITUP = [(0.0, standing()), (1.0, standing()), (2.2, standing(1.0, "forward")), (3.2, situp(1.0)),
                  (4.4, situp()), (5.4, situp())]


def from_standing(keys, pose, reps=2):
    """Dung -> chuyen qua cac tu the trong keys -> tap -> lam nguoc lai cho toi khi dung day."""
    start, work = keys[-1][0], reps * REP_SECONDS
    total = 2 * start + work

    def transition(t):
        for (t0, a), (t1, b) in zip(keys, keys[1:]):
            if t <= t1:
                return a + (b - a) * (t - t0) / (t1 - t0)
        return keys[-1][1]

    def at(t):
        if start <= t <= start + work:
            return pose(wave(((t - start) / REP_SECONDS) % 1.0))
        return transition(t if t < start else max(total - t, 0.0))
    return at, total


def marching(lift, step=0.6, steps=18, shank=0.25):
    """Nang dui luan phien len lift do, moi chan step giay; hong dung yen. shank: cang chan vat ra sau."""
    def at(t):
        body = standing()
        for side in (0, 1):
            index, phase = divmod((t - 1.0) / step, 1.0)
            thigh = lift * np.sin(np.pi * phase) if 0 <= index < steps and index % 2 == side else 0.0
            knee = body[ec.L_HIP + side] + THIGH * direction(180 - thigh)
            ankle = knee + SHANK * direction(180 + shank * thigh)
            body[ec.L_KNEE + side], body[ec.L_ANKLE + side] = knee, ankle
            body[29 + side], body[31 + side] = ankle + [0, -0.05, 0], ankle + [0, -0.06, 0.15]
        return body
    return at, 2.0 + steps * step


def butt_kicks(step=0.5, steps=12):
    """Chay got cham mong: cang chan gap ra sau, dui van thong xuong."""
    def at(t):
        body = standing()
        index, phase = divmod((t - 1.0) / step, 1.0)
        if 0 <= index < steps:
            side = int(index % 2)
            ankle = body[ec.L_KNEE + side] + SHANK * direction(180 + 110 * np.sin(np.pi * phase))
            body[ec.L_ANKLE + side], body[29 + side], body[31 + side] = ankle, ankle + [0, 0, -0.05], ankle + [0, -0.1, -0.05]
        return body
    return at, 2.0 + steps * step


def lunge(depth=0.0):
    """Chung chan: chan trai buoc len truoc, chan phai ra sau, ca hai ban chan van cham san."""
    body = standing()
    drop = np.array([0.0, 0.36 * depth, 0.0])
    body[:27] -= drop
    for side, sign in ((0, 1.0), (1, -1.0)):
        ankle = np.array([body[ec.L_HIP + side][0], ANKLE_HEIGHT, 0.45 * sign * depth])
        hip = body[ec.L_HIP + side]
        reach = np.linalg.norm(ankle - hip)
        along = (ankle - hip) / reach
        bend = np.sqrt(max(THIGH**2 - (reach / 2) ** 2, 0.0))
        knee = hip + along * reach / 2 + bend * np.array([0.0, -along[2], along[1]]) * -1.0
        body[ec.L_KNEE + side], body[ec.L_ANKLE + side] = knee, ankle
        body[29 + side], body[31 + side] = ankle + [0, -0.05, 0], ankle + [0, -0.06, 0.15]
    return body


SCENARIOS = {  # ten: (kich ban, so rep dung); bai khong ghi ra thi phai dem 0
    "squat_tay_dua_truoc": (cycles(lambda d: standing(d, "forward")), {"squat": 3}),
    "squat_tay_buong": (cycles(standing), {"squat": 3}),
    "push_up": (cycles(pushup), {"pushup": 3}),
    "dung_push_up_dung": (from_standing(STAND_TO_PUSHUP, pushup), {"pushup": 2}),
    "nhay_dang_tay_chan": (cycles(jack, reps=6, period=1.1), {"jack": 6}),
    "nang_cao_dui": (marching(85, step=0.5, steps=10), {"highknee": 10}),
    "gap_bung_tay_sau_dau": (cycles(situp), {"situp": 3}),
    "gap_bung_tay_duoi": (cycles(lambda d: situp(d, "knees")), {"situp": 3}),
    "dung_gap_bung_dung": (from_standing(STAND_TO_SITUP, situp), {"situp": 2}),
    "squat_nong": (cycles(standing, 0.35), {}),
    "push_up_nong": (cycles(pushup, 0.30), {}),
    "gap_bung_nua_chung": (cycles(situp, 0.30), {}),
    "dam_chan_thap": (marching(35), {}),
    "chay_got_cham_mong": (butt_kicks(), {}),
    "chi_gio_tay_sang_ben": (cycles(lambda d: jack(d, legs=False), period=1.1), {}),
    "chi_dang_chan": (cycles(lambda d: jack(d, arms=False), period=1.1), {}),
    "dung_yen": (cycles(standing, 0.0), {}),
    "gio_tay": (cycles(lambda d: standing(0.0, "up" if d > 0.5 else "down")), {}),
    "cui_cham_chan": (cycles(lambda d: standing(0.05 * d, bend=110 * d)), {}),
    "giu_plank": (cycles(pushup, 0.0), {}),
    "nam_yen": (cycles(situp, 0.0), {}),
}
YAWS = (0, 20, 45, 70, 90)
SIDE_VIEW_ONLY = {"gap_bung_nua_chung"}  # nhin tu phia chan thi khong do chac duoc than nang len bao nhieu
CONDITIONS = list(product((0, 5, 10, 15), (1.0, 0.7), (0, 1), (0.0, 0.05)))  # nghieng, nen z, nhieu, mat khung


def observe(body, yaw, distance, tilt, depth_scale, rng, frame_shift=0.0):
    """Chieu khung xuong qua camera va tra ve ket qua co dang giong MediaPipe."""
    angle, pitch = np.radians(yaw), np.radians(tilt)
    side, up, forward = body.T
    x = side * np.cos(angle) + forward * np.sin(angle)
    away = side * np.sin(angle) - forward * np.cos(angle)
    camera_height = 0.75 + distance * np.tan(pitch)
    y, z = camera_height - up, distance + away
    y, z = y * np.cos(pitch) - z * np.sin(pitch), y * np.sin(pitch) + z * np.cos(pitch)
    u = x / z * FOCAL / WIDTH + 0.5 + rng.normal(0, 0.0012, 33)
    v = y / z * FOCAL / HEIGHT + 0.5 + frame_shift + rng.normal(0, 0.002, 33)

    world = np.stack([x, y, z * depth_scale], axis=1)
    world -= (world[ec.L_HIP] + world[ec.R_HIP]) / 2
    world += rng.normal(0, 1, (33, 3)) * [0.006, 0.006, 0.015]

    vis = np.full(33, 0.95)
    if yaw > 60:
        vis[sorted(ec.RIGHT_POINTS)] = 0.45  # ben xa camera bi than che
    vis[(u < 0) | (u > 1) | (v < 0) | (v > 1)] = 0.10
    image = [SimpleNamespace(x=a, y=b, visibility=c, presence=c) for a, b, c in zip(u, v, vis)]
    return SimpleNamespace(pose_landmarks=[image],
                           pose_world_landmarks=[[SimpleNamespace(x=a, y=b, z=c) for a, b, c in world]])


def swap_leg_labels(result):
    """Gia lap loi cua MediaPipe: goi ten chan trai thanh chan phai va nguoc lai."""
    for points in (result.pose_landmarks[0], result.pose_world_landmarks[0]):
        points[25:33] = [points[index] for index in (26, 25, 28, 27, 30, 29, 32, 31)]


NOBODY = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])


def run(at, seconds, yaw=0, distance=3.2, tilt=5, depth_scale=1.0, seed=0, drop=0.0, fps=25, shift=None,
        swapped=None):
    """Chay mot kich ban; distance, shift, swapped la ham theo thoi gian. Tra ve cac bai co rep."""
    rng, analyzer = np.random.default_rng(seed), ec.ExerciseAnalyzer()
    for index in range(int(seconds * fps)):
        t = index / fps
        if rng.random() < drop:
            analyzer.update(NOBODY, WIDTH, HEIGHT, t)
            continue
        far = distance(t) if callable(distance) else distance
        result = observe(at(t), yaw, far, tilt, depth_scale, rng, shift(t) if shift else 0.0)
        if swapped and swapped(t):
            swap_leg_labels(result)
        analyzer.update(result, WIDTH, HEIGHT, t)
    return {name: count for name, count in analyzer.counts().items() if count}


def matrix_cases():
    return [(name, yaw, condition) for name, yaw, condition in product(SCENARIOS, YAWS, CONDITIONS)
            if yaw >= 45 or name not in SIDE_VIEW_ONLY]


def run_matrix_case(case):
    name, yaw, (tilt, depth_scale, seed, drop) = case
    (at, seconds), want = SCENARIOS[name]
    got = run(at, seconds, yaw, tilt=tilt, depth_scale=depth_scale, seed=seed, drop=drop)
    return case, want, got


class SimulationTest(unittest.TestCase):
    def test_matrix(self):
        """21 kich ban x 5 goc xoay x 32 dieu kien, tru SIDE_VIEW_ONLY = 3.296 luot chay."""
        cases = matrix_cases()
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
            wrong = [r for r in pool.map(run_matrix_case, cases, chunksize=20) if r[1] != r[2]]
        summary = "\n".join(f"{case}: dung {want}, dem {got}" for case, want, got in wrong[:15])
        self.assertEqual(len(wrong), 0, f"{len(wrong)}/{len(cases)} luot sai\n{summary}")

    def test_walking_back_before_the_set(self):
        """Bat webcam khi dung gan, lui ra xa roi tap ngay: khong duoc mat rep."""
        for yaw in YAWS:
            at, seconds = cycles(standing, reps=4, lead=3.0)
            got = run(at, seconds, yaw, distance=lambda t: 2.4 + 1.6 * min(t / 2.5, 1.0))
            self.assertEqual(got, {"squat": 4}, f"goc {yaw}")

    def test_walking_closer_before_the_set(self):
        for yaw in YAWS:
            at, seconds = cycles(standing, reps=4, lead=3.0)
            got = run(at, seconds, yaw, distance=lambda t: 4.0 - 1.5 * min(t / 2.5, 1.0))
            self.assertEqual(got, {"squat": 4}, f"goc {yaw}")

    def test_frame_shift_hides_only_the_ankles(self):
        """Dam bao hai bai kiem thu ben duoi that su mat co chan ma van thay goi."""
        for yaw, depth in product(YAWS, (0.0, 0.5, 1.0)):
            result = observe(standing(depth), yaw, 3.2, 5, 1.0, np.random.default_rng(0), ANKLES_HIDDEN)
            y = [point.y for point in result.pose_landmarks[0]]
            self.assertGreater(min(y[ec.L_ANKLE], y[ec.R_ANKLE]), 1.0)
            self.assertLess(min(y[ec.L_KNEE], y[ec.R_KNEE]), 1.0)

    def test_ankles_leave_the_frame_during_a_rep(self):
        """Co chan ra khoi khung khi dang ha xuong, goi van thay: rep do van phai duoc tinh."""
        at, seconds = cycles(standing, reps=1)
        for yaw in YAWS:
            got = run(at, seconds, yaw, shift=lambda t: ANKLES_HIDDEN if t > 1.9 else 0.0)
            self.assertEqual(got, {"squat": 1}, f"goc {yaw}")

    def test_ankles_never_visible(self):
        """Khong thay co chan ngay tu dau: khong duoc dem."""
        at, seconds = cycles(standing)
        for yaw in YAWS:
            self.assertEqual(run(at, seconds, yaw, shift=lambda t: ANKLES_HIDDEN), {}, f"goc {yaw}")

    def test_low_frame_rate(self):
        names = "squat_tay_buong", "push_up", "nhay_dang_tay_chan", "nang_cao_dui", "gap_bung_tay_sau_dau"
        for name, yaw in product(names, YAWS):
            (at, seconds), want = SCENARIOS[name]
            self.assertEqual(run(at, seconds, yaw, fps=10), want, f"{name}, goc {yaw}")

    def test_marching_is_not_a_squat(self):
        """Di tai cho va nang cao dui lam goi gap nhung hong khong ha: khong duoc dem."""
        for lift, yaw in product((35, 60, 90), YAWS):
            at, seconds = marching(lift)
            self.assertNotIn("squat", run(at, seconds, yaw), f"nang dui {lift} do, goc {yaw}")

    def test_fast_high_knees(self):
        """Chay nang cao dui 4 buoc moi giay."""
        at, seconds = marching(85, step=0.25, steps=18)
        for yaw in YAWS:
            self.assertEqual(run(at, seconds, yaw), {"highknee": 18}, f"goc {yaw}")

    def test_swapped_leg_labels(self):
        """MediaPipe doi nham chan trai/phai giua luc nang dui (hay gap khi nguoc sang, nhin ngang)."""
        at, seconds = marching(85, step=0.6, steps=18)
        for yaw, period in product(YAWS, (0.35, 0.8, 1.3)):
            got = run(at, seconds, yaw, swapped=lambda t: int(t / period) % 2)
            self.assertEqual(got, {"highknee": 18}, f"goc {yaw}, doi nhan moi {period} giay")

    def test_ankles_leave_the_frame_during_a_high_knee(self):
        at, seconds = marching(85, step=1.0, steps=1)
        for yaw in YAWS:
            got = run(at, seconds, yaw, shift=lambda t: ANKLES_HIDDEN if t > 1.5 else 0.0)
            self.assertEqual(got, {"highknee": 1}, f"goc {yaw}")

    def test_fast_jumping_jacks(self):
        at, seconds = cycles(jack, reps=10, period=0.65)
        for yaw in YAWS:
            self.assertEqual(run(at, seconds, yaw), {"jack": 10}, f"goc {yaw}")

    def test_lunge_is_not_a_high_knee(self):
        """Chung chan co mot dui nam ngang nhung ban chan khong nhac khoi san."""
        at, seconds = cycles(lunge)
        for yaw in YAWS:
            self.assertNotIn("highknee", run(at, seconds, yaw), f"goc {yaw}")

    def test_kneeling_pushup(self):
        at, seconds = cycles(lambda d: pushup(d, kneeling=True))
        for yaw in YAWS:
            self.assertEqual(run(at, seconds, yaw), {"pushup": 3}, f"goc {yaw}")

    def test_label_follows_the_posture(self):
        """Chong day xong roi dung len ngay: nhan khong duoc con la PUSH-UP."""
        at, seconds = from_standing(STAND_TO_PUSHUP, pushup)
        rng, analyzer, labels = np.random.default_rng(0), ec.ExerciseAnalyzer(), []
        for index in range(int(seconds * 25)):
            analyzer.update(observe(at(index / 25), 90, 3.2, 5, 1.0, rng), WIDTH, HEIGHT, index / 25)
            label = analyzer.label(index / 25)[0]
            if label != "SQUAT" and label not in labels[-1:]:  # SQUAT co the thoang hien luc cui xuong
                labels.append(label)
        self.assertEqual(labels, ["STANDING - READY", "PLANK - READY", "PUSH-UP", "STANDING - READY"])


class StateMachineTest(unittest.TestCase):
    def count(self, *steps):
        counter = ec.RepCounter()
        for t, progress in steps:
            counter.update(progress, t)
        return counter

    def test_full_rep(self):
        self.assertEqual(self.count((0, 0.0), (1, 0.5), (2, 1.0), (3, 0.5), (4, 0.1)).count, 1)

    def test_first_rise_from_the_bottom_is_ignored(self):
        self.assertEqual(self.count((0, 1.0), (1, 0.5), (2, 0.0)).count, 0)

    def test_shallow_rep_is_reported_but_not_counted(self):
        counter = self.count((0, 0.0), (1, 0.5), (2, 0.7), (3, 0.1))
        self.assertEqual((counter.count, counter.partial_time), (0, 3))

    def test_too_fast_is_noise(self):
        self.assertEqual(self.count((0, 0.0), (0.1, 0.5), (0.2, 1.0), (0.3, 0.0)).count, 0)

    def test_jitter_at_the_bottom_counts_once(self):
        steps = [(0, 0.0), (1, 0.5), (2, 0.8), (3, 0.6), (4, 0.9), (5, 0.5), (6, 1.0), (7, 0.1)]
        self.assertEqual(self.count(*steps).count, 1)

    def test_lift_cut_in_two_by_bad_frames_counts_once(self):
        """Cung mot chan: nghi 0,1 giay la nhieu, nghi 0,3 giay la lan nang moi."""
        for rest, want in ((0.1, 1), (0.3, 2)):
            counter = ec.TwoSideCounter(ec.MIN_FAST_REP_SECONDS, ec.MIN_REST_SECONDS)
            for t, lift in ((0, 0.0), (0.2, 1.0), (0.3, 1.0), (0.6, 0.0), (0.6 + rest, 1.0), (0.7 + rest, 1.0), (1.0 + rest, 0.0)):
                counter.update((lift, 0.0), t)
            self.assertEqual(counter.count, want, f"nghi {rest} giay")


# Sai so da biet: lan nang dui cuoi cung khong con thay co chan trong khung hinh nen khong duoc dem.
KNOWN_ERRORS = {"highknee_indoor_48633.mp4": -1}


class VideoTest(unittest.TestCase):
    def test_labelled_videos(self):
        """Chay MediaPipe that tren cac video trong test_videos, so voi so rep dem bang mat."""
        labels = evaluate.read_labels(evaluate.DEFAULT_LABELS)
        ec.ensure_model(ec.DEFAULT_MODEL)
        with ProcessPoolExecutor(min(len(labels), max(1, (os.cpu_count() or 2) // 4))) as pool:
            results = list(pool.map(evaluate.count_video, [video for video, _, _ in labels]))
        for (video, exercise, reps), result in zip(labels, results):
            with self.subTest(video=video.name):
                want = reps + KNOWN_ERRORS.get(video.name, 0)
                self.assertEqual(result.counts, {**dict.fromkeys(evaluate.EXERCISES, 0), exercise: want})


class FakeCamera:
    """Webcam gia: phat mot video bang dong ho that; khong bao hieu het phim ma ngat nhu rut camera."""

    def __init__(self, path):
        self.video, self.start = ec.cv2.VideoCapture(str(path)), None
        self.fps, self.index = self.video.get(ec.cv2.CAP_PROP_FPS), 0

    def isOpened(self):
        return self.video.isOpened()

    def get(self, prop):
        return self.video.get(prop)

    def read(self):
        self.start = self.start or ec.time.perf_counter()
        # Nhu webcam that: bo qua cac khung da cu, doi khung moi neu xu ly nhanh hon camera.
        while self.index < int((ec.time.perf_counter() - self.start) * self.fps):
            self.video.grab()
            self.index += 1
        ec.time.sleep(max(0.0, self.index / self.fps - (ec.time.perf_counter() - self.start)))
        self.index += 1
        return self.video.read()

    def release(self):
        self.video.release()


class WebcamLoopTest(unittest.TestCase):
    def test_main_loop_counts_from_a_live_source(self):
        """Chay ca vong lap webcam trong main() (lat guong, dong ho that, ve bang thong tin)."""
        camera = FakeCamera(ec.DEFAULT_VIDEO_DIR / "pushup_side_32308.mp4")
        seen = []
        real_hud = ec.draw_hud

        def spy(frame, analyzer, fps, t):
            seen.append(analyzer)
            real_hud(frame, analyzer, fps, t)

        with mock.patch.object(ec, "open_source", return_value=(camera, True)), \
                mock.patch.object(ec, "draw_hud", spy), \
                mock.patch.object(sys, "argv", ["exercise_counter.py"]), \
                mock.patch.multiple(ec.cv2, namedWindow=mock.DEFAULT, imshow=mock.DEFAULT, destroyAllWindows=mock.DEFAULT,
                                    waitKey=mock.Mock(return_value=-1), getWindowProperty=mock.Mock(return_value=1)):
            ec.main()
        self.assertGreater(len(seen), 100)
        self.assertEqual(seen[-1].counts(), {**dict.fromkeys(ec.EXERCISES, 0), "pushup": 5})


if __name__ == "__main__":
    unittest.main(verbosity=2)
