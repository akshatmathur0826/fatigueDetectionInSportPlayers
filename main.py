import time
import os
import json
import platform
import argparse

import cv2  # pyright: ignore
import numpy as np
import depthai as dai  # pyright: ignore
from mediapipe import solutions as mp_solutions  # pyright: ignore

from logger import ExcelLoggerConfig, ExcelLogger
from shoulder_module import ShoulderTracker
from elbow_module import ElbowTracker
from trunk_module import TrunkTracker                # FRONT VIEW: lateral lean
from trunk_flex_module import TrunkFlexTracker       # SIDE VIEW: flex/ext (webcam)
from avatar_rendered import AvatarRenderer

mp_pose = mp_solutions.pose
mp_drawing = mp_solutions.drawing_utils
DrawingSpec = mp_drawing.DrawingSpec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--no-avatar",
        action="store_true",
        help="Disable the avatar overlay + speech",
    )
    return p.parse_args()


# -------------------- Thresholds (single source of truth) --------------------
F_WARN = 0.10
F_FAT = 0.18
F_STOP = 0.25

# -------------------- Countdown gating --------------------
BASELINE_COUNTDOWN_S = 10.0

excel_logger = None

# -------------------- Global landmark groups --------------------
NUM_LM = len(mp_pose.PoseLandmark)

RIGHT_INDICES = [lm.value for lm in mp_pose.PoseLandmark if lm.name.startswith("RIGHT_")]
RIGHT_SET = set(RIGHT_INDICES)

TRUNK_INDICES = [
    mp_pose.PoseLandmark.LEFT_HIP.value,
    mp_pose.PoseLandmark.RIGHT_HIP.value,
    mp_pose.PoseLandmark.LEFT_SHOULDER.value,
    mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
]

LEFT_SHOULDER_IDX = mp_pose.PoseLandmark.LEFT_SHOULDER.value
RIGHT_SHOULDER_IDX = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
LEFT_ELBOW_IDX = mp_pose.PoseLandmark.LEFT_ELBOW.value
RIGHT_ELBOW_IDX = mp_pose.PoseLandmark.RIGHT_ELBOW.value


# -------------------- Fatigue severity & color helpers --------------------
def severity_to_color(severity: int):
    if severity <= 0:
        return (0, 255, 0)       # green
    if severity == 1:
        return (0, 255, 255)     # yellow
    if severity == 2:
        return (0, 165, 255)     # orange
    return (0, 0, 255)           # red


def shoulder_severity_for_side(side: str, fatigue_flag, fatigue_progress_flag, extreme_fatigue) -> int:
    if extreme_fatigue[side]:
        return 3
    if fatigue_progress_flag[side]:
        return 2
    if fatigue_flag[side]:
        return 1
    return 0


def elbow_severity_for_side(side: str, fatigue_flag, fatigue_progress_flag) -> int:
    if fatigue_progress_flag[side]:
        return 2
    if fatigue_flag[side]:
        return 1
    return 0


def trunk_severity_from_comp(trunk_lat_comp: bool, trunk_flex_comp: bool) -> int:
    return 3 if (trunk_lat_comp or trunk_flex_comp) else 0


# -------------------- Health bar helpers (green -> yellow -> orange -> red) --------------------
def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _lerp_int(a: int, b: int, t: float) -> int:
    return int(round(a + (b - a) * t))


def fatigue_to_bgr(F: float) -> tuple[int, int, int]:
    F = _clip01(F)

    green = (0, 255, 0)
    yellow = (0, 255, 255)
    orange = (0, 165, 255)
    red = (0, 0, 255)

    if F < F_WARN:
        t = (F / max(F_WARN, 1e-6))
        return (
            _lerp_int(green[0], yellow[0], t),
            _lerp_int(green[1], yellow[1], t),
            _lerp_int(green[2], yellow[2], t),
        )
    if F < F_FAT:
        t = (F - F_WARN) / max((F_FAT - F_WARN), 1e-6)
        return (
            _lerp_int(yellow[0], orange[0], t),
            _lerp_int(yellow[1], orange[1], t),
            _lerp_int(yellow[2], orange[2], t),
        )
    if F < F_STOP:
        t = (F - F_FAT) / max((F_STOP - F_FAT), 1e-6)
        return (
            _lerp_int(orange[0], red[0], t),
            _lerp_int(orange[1], red[1], t),
            _lerp_int(orange[2], red[2], t),
        )
    return red


class FatigueSmoother:
    def __init__(self, alpha_up: float = 0.25, alpha_down_active: float = 0.02, alpha_down_rest: float = 0.08):
        self.F = 0.0
        self.alpha_up = float(alpha_up)
        self.alpha_down_active = float(alpha_down_active)
        self.alpha_down_rest = float(alpha_down_rest)

    def update(self, raw_F: float, is_resting: bool) -> float:
        raw_F = _clip01(raw_F)

        if raw_F >= self.F:
            a = self.alpha_up
        else:
            a = self.alpha_down_rest if is_resting else self.alpha_down_active

        self.F = self.F + a * (raw_F - self.F)
        self.F = _clip01(self.F)
        return self.F


def draw_health_bar(
    frame: np.ndarray,
    F_bar: float,
    x: int = 10,
    y: int = 55,
    w: int = 360,
    h: int = 18,
    label: str = "Health",
):
    """
    Draws a 'health' bar that decreases as fatigue increases.
    - fill proportion = health = (1 - F_bar)
    - color = gradient green->yellow->orange->red based on fatigue
    """
    F_bar = _clip01(F_bar)
    health = 1.0 - F_bar

    cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)

    for thr in (F_WARN, F_FAT, F_STOP):
        tx = x + int(w * (1.0 - thr))
        cv2.line(frame, (tx, y), (tx, y + h), (0, 0, 0), 1)

    fill_w = int(w * health)
    if fill_w > 0:
        color = fatigue_to_bgr(F_bar)
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)

    pct = int(round(health * 100.0))
    txt = f"{label}: {pct:3d}%"
    cv2.putText(frame, txt, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.putText(frame, txt, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def is_resting_from_vel(shoulder_ang_velocity, elbow_ang_velocity, vel_thresh_deg_s: float = 15.0) -> bool:
    vals = []
    for side in ("left", "right"):
        v1 = shoulder_ang_velocity.get(side, None) if shoulder_ang_velocity is not None else None
        v2 = elbow_ang_velocity.get(side, None) if elbow_ang_velocity is not None else None
        if v1 is not None:
            vals.append(abs(float(v1)))
        if v2 is not None:
            vals.append(abs(float(v2)))
    if len(vals) == 0:
        return False
    return max(vals) < float(vel_thresh_deg_s)


# -------------------- Depth helpers --------------------
def depth_at_uv(depth_frame: np.ndarray, u: int, v: int, r: int = 2) -> float | None:
    """Median depth in patch around (u,v), ignoring zeros."""
    h, w = depth_frame.shape[:2]
    u = int(np.clip(u, 0, w - 1))
    v = int(np.clip(v, 0, h - 1))
    x0 = max(u - r, 0)
    x1 = min(u + r + 1, w)
    y0 = max(v - r, 0)
    y1 = min(v + r + 1, h)
    patch = depth_frame[y0:y1, x0:x1]
    vals = patch[patch > 0]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def depth_to_meters(depth_val: float, depth_frame: np.ndarray) -> float:
    """uint16/uint32 => mm -> m, float => already meters."""
    if depth_frame.dtype in (np.uint16, np.uint32):
        return depth_val * 1e-3
    return depth_val


# -------------------- Kalman filter (depth z only, meters) --------------------
class KalmanDepth1D_M:
    """Constant-velocity Kalman filter for depth z in meters. State x=[z, vz]^T."""
    def __init__(self, z0_m: float = 0.0):
        self.x = np.array([[z0_m], [0.0]], dtype=np.float32)
        self.P = np.eye(2, dtype=np.float32) * 1.0

        self.q_z = 5e-5
        self.q_v = 2e-4
        self.r_base = 5e-4
        self.last_t: float | None = None

    def predict(self, dt: float) -> None:
        Fm = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float32)
        Q = np.array([[self.q_z, 0.0], [0.0, self.q_v]], dtype=np.float32) * max(dt, 1e-3)
        self.x = Fm @ self.x
        self.P = Fm @ self.P @ Fm.T + Q

    def update(self, z_meas_m: float, R: float) -> None:
        H = np.array([[1.0, 0.0]], dtype=np.float32)
        z = np.array([[z_meas_m]], dtype=np.float32)

        y = z - (H @ self.x)
        S = H @ self.P @ H.T + np.array([[R]], dtype=np.float32)
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(2, dtype=np.float32)
        self.P = (I - K @ H) @ self.P

    def step(self, z_meas_m: float | None, visibility: float, now: float) -> float:
        if self.last_t is None:
            self.last_t = now
            if z_meas_m is not None:
                self.x[0, 0] = float(z_meas_m)
            return float(self.x[0, 0])

        dt = float(now - self.last_t)
        self.last_t = now
        dt = max(min(dt, 0.2), 1e-3)

        self.predict(dt)

        if z_meas_m is not None:
            vis = float(np.clip(visibility, 0.0, 1.0))
            R = float(self.r_base * (1.0 + 10.0 * (1.0 - vis) ** 2))
            self.update(float(z_meas_m), R)

        return float(self.x[0, 0])


_joint_kf: dict[int, KalmanDepth1D_M] = {}


# -------------------- Intrinsics + backprojection --------------------
def try_get_intrinsics_from_start_handle(start_handle, w: int, h: int):
    if start_handle is None or not hasattr(start_handle, "readCalibration"):
        return None
    try:
        calib = start_handle.readCalibration()
    except Exception:
        return None

    candidate_names = ["RGB", "CAM_A", "CAM_B", "CAM_C", "CAM_D", "CAM_E", "CAM_F", "CAM_G", "CAM_H"]
    for nm in candidate_names:
        sock = getattr(dai.CameraBoardSocket, nm, None)
        if sock is None:
            continue
        try:
            K = np.array(calib.getCameraIntrinsics(sock, (w, h)), dtype=np.float32)
            if K.shape == (3, 3) and K[0, 0] > 1e-3:
                return K
        except Exception:
            continue
    return None


def backproject_uv_to_xyz(u: int, v: int, z_m: float, K: np.ndarray) -> np.ndarray:
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    X = (float(u) - cx) * float(z_m) / fx
    Y = (float(v) - cy) * float(z_m) / fy
    return np.array([X, Y, float(z_m)], dtype=np.float32)


# -------------------- Side drawing helper (RIGHT-only, colored by severity) --------------------
def draw_side_right_only(
    frame_side: np.ndarray,
    results_side,
    joint_severity: list[int] | None,
    trunk_flex_angle,
    trunk_flex_base,
    trunk_flex_comp,
    trunk_flex_delta_mean,
    trunk_flex_sd_ratio,
):
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FS = 0.70
    TH = 2

    y = 40
    if trunk_flex_angle is not None and trunk_flex_base is not None:
        cv2.putText(
            frame_side,
            f"Flex trunk: {trunk_flex_angle:4.1f} (base {trunk_flex_base:4.1f})",
            (10, y),
            FONT,
            FS,
            (0, 0, 0),
            TH,
        )
        y += 28

    if trunk_flex_delta_mean is not None and trunk_flex_sd_ratio is not None:
        cv2.putText(
            frame_side,
            f"Flex mean: {abs(trunk_flex_delta_mean):4.1f}  SD ratio: {trunk_flex_sd_ratio:4.2f}",
            (10, y),
            FONT,
            FS,
            (0, 0, 0),
            TH,
        )
        y += 28

    if trunk_flex_comp:
        cv2.putText(
            frame_side,
            "Trunk comp: flex/ext",
            (10, y),
            FONT,
            0.78,
            (0, 0, 200),
            2,
        )

    if results_side is None or not results_side.pose_landmarks:
        return

    landmark_drawing_spec_side = {}
    for idx in range(NUM_LM):
        if idx in RIGHT_SET:
            landmark_drawing_spec_side[idx] = DrawingSpec(color=(50, 50, 50), thickness=1, circle_radius=2)
        else:
            landmark_drawing_spec_side[idx] = DrawingSpec(color=(0, 0, 0), thickness=0, circle_radius=0)

    right_connections = []
    connection_drawing_spec_side = {}
    for conn in mp_pose.POSE_CONNECTIONS:
        a, b = conn
        if a in RIGHT_SET and b in RIGHT_SET:
            right_connections.append(conn)
            if joint_severity is None:
                color = (80, 80, 80)
                thickness = 2
            else:
                sev = max(joint_severity[a], joint_severity[b])
                color = severity_to_color(sev)
                thickness = 2 + sev
            connection_drawing_spec_side[conn] = DrawingSpec(color=color, thickness=thickness, circle_radius=0)

    mp_drawing.draw_landmarks(
        frame_side,
        results_side.pose_landmarks,
        right_connections,
        landmark_drawing_spec=landmark_drawing_spec_side,
        connection_drawing_spec=connection_drawing_spec_side,
    )


def main(avatar_enabled: bool = True):
    global excel_logger

    avatar_enabled = bool(avatar_enabled)

    # start_time is now the TRUE tracking start time (after countdown)
    start_time: float | None = None

    # rgbd_first_time anchors the countdown start
    rgbd_first_time: float | None = None
    countdown_end: float | None = None
    tracking_started = False

    shoulder_tracker: ShoulderTracker | None = None
    elbow_tracker: ElbowTracker | None = None
    trunk_lat_tracker: TrunkTracker | None = None
    trunk_flex_tracker: TrunkFlexTracker | None = None

    prev_shoulder_fatigue = {"left": False, "right": False}

    # Avatar (picture-in-picture)
    avatar: AvatarRenderer | None = None
    avatar_ready = False
    avatar_last_state: str | None = None
    avatar_init_time: float | None = time.time()  # start avatar timer immediately

    # ---- FIX: separate smoothers ----
    fatigue_smoother_ui = FatigueSmoother(alpha_up=0.25, alpha_down_active=0.02, alpha_down_rest=0.08)
    fatigue_smoother_avatar = FatigueSmoother(alpha_up=0.35, alpha_down_active=0.02, alpha_down_rest=0.10)

    # ---- Sticky fatigue ----
    F_sticky = 0.0   # fatigue never goes down
    stage_idx = 0    # 0=OK, 1=WARN, 2=FATIGUED, 3=STOP

    # Keep last computed severity (for side display when OAK frame missing)
    joint_severity_last: list[int] | None = None

    # Side camera (webcam) on RIGHT side
    cap_side = cv2.VideoCapture(1)
    cap_side.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap_side.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap_side.set(cv2.CAP_PROP_FPS, 30)
    cap_side.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    pose_front = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_side = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    needed_depth_idxs = {
        mp_pose.PoseLandmark.LEFT_SHOULDER.value,
        mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
        mp_pose.PoseLandmark.LEFT_ELBOW.value,
        mp_pose.PoseLandmark.RIGHT_ELBOW.value,
        mp_pose.PoseLandmark.LEFT_HIP.value,
        mp_pose.PoseLandmark.RIGHT_HIP.value,
        mp_pose.PoseLandmark.LEFT_WRIST.value,
        mp_pose.PoseLandmark.RIGHT_WRIST.value,
        mp_pose.PoseLandmark.LEFT_KNEE.value,
        mp_pose.PoseLandmark.RIGHT_KNEE.value,
    }

    WIN_FRONT = "Front Cam"
    WIN_SIDE = "Side Cam"

    cv2.namedWindow(WIN_FRONT, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_SIDE, cv2.WINDOW_NORMAL)

    FRONT_DISPLAY_W, FRONT_DISPLAY_H = 1920, 1080
    SIDE_DISPLAY_W, SIDE_DISPLAY_H = 960, 540

    frame_side = None
    results_side = None
    lm_side = None
    trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
    trunk_flex_comp = False

    # UI defaults before tracking starts
    rep_counts = {"left": 0, "right": 0}
    rep_event = {"left": 0, "right": 0}

    with dai.Pipeline() as p:
        rgbd_node = p.create(dai.node.RGBD).build(
            True,
            dai.node.StereoDepth.PresetMode.DEFAULT,
            (640, 400),
            30,
        )
        q_rgbd = rgbd_node.rgbd.createOutputQueue(maxSize=4, blocking=False)
        start_handle = p.start()

        intrinsics_K = None
        last_print = 0.0

        try:
            while p.isRunning():
                now = time.time()

                # Lazy avatar init (only after tracking started, only if enabled)
                if (
                    avatar_enabled
                    and (not avatar_ready)
                    and (avatar_init_time is not None)
                    # and ((now - avatar_init_time) > 0.5)
                    and (start_time is not None)
                ):
                    try:
                        avatar = AvatarRenderer(
                            root=os.path.dirname(os.path.abspath(__file__)),
                            fps=30,
                        )
                        avatar_ready = True
                        avatar_last_state = None
                        avatar.speak_async("Get set. Focus up..")
                    except Exception as e:
                        if (now - last_print) > 2.0:
                            print("[warn] avatar init failed:", e)

                # 1) SIDE CAM ALWAYS (pose landmarks can run anytime)
                cap_side.grab()
                ret_s, frame_side = cap_side.retrieve()

                if ret_s and frame_side is not None:
                    side_rgb = cv2.cvtColor(frame_side, cv2.COLOR_BGR2RGB)
                    results_side = pose_side.process(side_rgb)
                    lm_side = results_side.pose_landmarks.landmark if results_side.pose_landmarks else None

                    # Only run trunk_flex_tracker AFTER tracking has started
                    if tracking_started and start_time is not None and trunk_flex_tracker is not None:
                        (
                            trunk_flex_angle,
                            trunk_flex_base,
                            trunk_flex_comp,
                            trunk_flex_delta_mean,
                            trunk_flex_sd_ratio,
                        ) = trunk_flex_tracker.update(lm_side)
                    else:
                        trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
                        trunk_flex_comp = False
                else:
                    frame_side = None
                    results_side = None
                    lm_side = None
                    trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
                    trunk_flex_comp = False

                # 2) OAK FRAME
                msg = q_rgbd.tryGet()
                if msg is None:
                    # Side display still runs; if tracking not started -> neutral
                    if frame_side is not None:
                        if tracking_started and avatar_enabled and joint_severity_last is not None:
                            sev_for_side = joint_severity_last
                        else:
                            sev_for_side = None

                        draw_side_right_only(
                            frame_side,
                            results_side,
                            joint_severity=sev_for_side,
                            trunk_flex_angle=trunk_flex_angle if tracking_started else None,
                            trunk_flex_base=trunk_flex_base if tracking_started else None,
                            trunk_flex_comp=trunk_flex_comp if tracking_started else False,
                            trunk_flex_delta_mean=trunk_flex_delta_mean if tracking_started else None,
                            trunk_flex_sd_ratio=trunk_flex_sd_ratio if tracking_started else None,
                        )
                        side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                        cv2.imshow(WIN_SIDE, side_show)

                    key = cv2.waitKey(1) & 0xFF

                    # Toggle avatar (runtime) + fatigue coloring
                    if key in (ord("a"), ord("A")):
                        avatar_enabled = not avatar_enabled
                        print(f"[ui] Avatar {'ENABLED' if avatar_enabled else 'DISABLED'}")
                        if not avatar_enabled:
                            avatar_init_time = None
                        elif avatar_enabled and tracking_started and (not avatar_ready):
                            avatar_init_time = now  # restart lazy init timer

                    if key in (27, ord("q")):
                        break
                    continue

                rgb_msg = msg.getRGBFrame()
                rgb_frame = rgb_msg.getCvFrame() if hasattr(rgb_msg, "getCvFrame") else rgb_msg

                depth_msg = msg.getDepthFrame()
                depth = depth_msg.getFrame() if hasattr(depth_msg, "getFrame") else depth_msg

                FONT = cv2.FONT_HERSHEY_SIMPLEX
                h_f, w_f = rgb_frame.shape[:2]

                # Anchor countdown on FIRST RGBD frame (but do NOT start tracking yet)
                if rgbd_first_time is None:
                    rgbd_first_time = now
                    countdown_end = rgbd_first_time + BASELINE_COUNTDOWN_S
                    print("[init] RGBD first frame received; countdown started")

                assert countdown_end is not None

                # Always run front MediaPipe for display
                rgb_for_mp = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
                results_front = pose_front.process(rgb_for_mp)
                lm_front = results_front.pose_landmarks.landmark if results_front.pose_landmarks else None

                # -------------------- Countdown phase: NO TRACKING --------------------
                remaining = float(countdown_end - now)
                if (not tracking_started) and (remaining > 0.0):
                    # Countdown text
                    msg_txt = f"Starting tracking in {int(np.ceil(remaining))}s..."
                    (tw, _), _ = cv2.getTextSize(msg_txt, FONT, 0.95, 2)
                    cv2.putText(
                        rgb_frame,
                        msg_txt,
                        (w_f // 2 - tw // 2, 30),
                        FONT,
                        0.95,
                        (0, 200, 200),
                        2,
                    )

                    # Neutral front skeleton (no fatigue colors)
                    if results_front.pose_landmarks:
                        landmark_spec = DrawingSpec(color=(50, 50, 50), thickness=1, circle_radius=1)
                        neutral = DrawingSpec(color=(80, 80, 80), thickness=2, circle_radius=0)
                        connection_drawing_spec = {conn: neutral for conn in mp_pose.POSE_CONNECTIONS}

                        mp_drawing.draw_landmarks(
                            rgb_frame,
                            results_front.pose_landmarks,
                            mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=landmark_spec,
                            connection_drawing_spec=connection_drawing_spec,
                        )

                    # Avatar ON/OFF indicator
                    cv2.putText(
                        rgb_frame,
                        f"Avatar: {'ON' if avatar_enabled else 'OFF'} (press A)",
                        (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        2,
                    )
                    cv2.putText(
                        rgb_frame,
                        f"Avatar: {'ON' if avatar_enabled else 'OFF'} (press A)",
                        (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        1,
                    )

                    # Reps show 0 during countdown
                    rep_txt = "Reps  L:0  R:0"
                    (font_w, _), _ = cv2.getTextSize(rep_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                    pad = 10
                    x_rep = w_f - font_w - pad
                    y_rep = 35
                    cv2.putText(rgb_frame, rep_txt, (x_rep, y_rep),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3)
                    cv2.putText(rgb_frame, rep_txt, (x_rep, y_rep),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

                    # Side view neutral during countdown (no trunk_flex tracking)
                    if frame_side is not None:
                        draw_side_right_only(
                            frame_side,
                            results_side,
                            joint_severity=None,
                            trunk_flex_angle=None,
                            trunk_flex_base=None,
                            trunk_flex_comp=False,
                            trunk_flex_delta_mean=None,
                            trunk_flex_sd_ratio=None,
                        )

                    # Show windows
                    front_show = cv2.resize(rgb_frame, (FRONT_DISPLAY_W, FRONT_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                    cv2.imshow(WIN_FRONT, front_show)

                    if frame_side is not None:
                        side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                        cv2.imshow(WIN_SIDE, side_show)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("a"), ord("A")):
                        avatar_enabled = not avatar_enabled
                        print(f"[ui] Avatar {'ENABLED' if avatar_enabled else 'DISABLED'}")
                        if not avatar_enabled:
                            avatar_init_time = None
                    if key in (27, ord("q")):
                        break

                    continue  # IMPORTANT: skip ALL tracking/logging until countdown ends

                # -------------------- Start tracking (once) --------------------
                if not tracking_started:
                    tracking_started = True

                    # True tracking start is the END of countdown
                    start_time = float(countdown_end)

                    # reset Kalman filters so countdown frames don't affect tracking
                    _joint_kf.clear()

                    shoulder_tracker = ShoulderTracker(start_time)
                    elbow_tracker = ElbowTracker(start_time)
                    trunk_lat_tracker = TrunkTracker(start_time)
                    trunk_flex_tracker = TrunkFlexTracker(start_time)

                    excel_logger = ExcelLogger(
                        start_time_s=start_time,
                        cfg=ExcelLoggerConfig(out_dir="logs", flush_every_n_rows=60),
                    )

                    # reset fatigue sticky + stage
                    F_sticky = 0.0
                    stage_idx = 0

                    # allow avatar lazy init after tracking starts
                    if avatar_enabled and (not avatar_ready):
                        avatar_init_time = time.time()

                    print("[init] tracking started (after 10s countdown)")

                assert start_time is not None
                assert shoulder_tracker is not None
                assert elbow_tracker is not None
                assert trunk_lat_tracker is not None
                assert trunk_flex_tracker is not None

                h, w = rgb_frame.shape[:2]

                if intrinsics_K is None:
                    intrinsics_K = try_get_intrinsics_from_start_handle(start_handle, w, h)

                if now - last_print > 2.0:
                    last_print = now

                # -------------------- Metric points (depth + backprojection) --------------------
                metric_points: dict[int, np.ndarray] = {}
                if lm_front is not None:
                    t = time.time()
                    for idx in needed_depth_idxs:
                        L = lm_front[idx]
                        u = int(L.x * w)
                        v = int(L.y * h)

                        d_raw = depth_at_uv(depth, u, v, r=2)
                        z_m = depth_to_meters(d_raw, depth) if d_raw is not None else None
                        meas_valid = (float(L.visibility) >= 0.5) and (z_m is not None)

                        if idx not in _joint_kf:
                            _joint_kf[idx] = KalmanDepth1D_M(z0_m=z_m if z_m is not None else 0.0)

                        z_filt_m = _joint_kf[idx].step(
                            z_meas_m=z_m if meas_valid else None,
                            visibility=float(L.visibility),
                            now=t,
                        )

                        if intrinsics_K is not None and meas_valid:
                            metric_points[idx] = backproject_uv_to_xyz(u, v, z_filt_m, intrinsics_K)

                (
                    abduction_angles,
                    baseline_val,
                    current_val,
                    fatigue_flag,
                    fatigue_progress_flag,
                    extreme_fatigue,
                    drop_pct,
                    baseline_counts,
                    hand_on_hips,
                    hand_on_knees,
                    ang_velocity,
                    vel_loss,
                    rep_counts,
                    rep_event
                ) = shoulder_tracker.process_front_landmarks(
                    lm_front,
                    rgb_frame.shape,
                    metric_points=metric_points if len(metric_points) > 0 else None,
                )

                (
                    elbow_angles,
                    elbow_baseline_val,
                    elbow_current_val,
                    elbow_fatigue_flag,
                    elbow_fatigue_progress_flag,
                    elbow_drop_pct,
                    elbow_baseline_counts,
                    elbow_ang_velocity,
                    elbow_vel_loss,
                ) = elbow_tracker.process_front_landmarks(lm_front, rgb_frame.shape)

                (
                    trunk_lat_angle,
                    trunk_lat_base,
                    trunk_lat_comp,
                    trunk_lat_delta_mean,
                    trunk_lat_sd_ratio,
                ) = trunk_lat_tracker.update(
                    lm_front,
                    metric_points=metric_points if len(metric_points) > 0 else None,
                )

                for side in ("left", "right"):
                    if fatigue_flag[side] and not prev_shoulder_fatigue[side]:
                        print(f"[{side}] Shoulder fatigue detected -> BUZZER")
                    prev_shoulder_fatigue[side] = fatigue_flag[side]

                # -------------------- Severity map --------------------
                joint_severity = [0] * NUM_LM

                joint_severity[LEFT_SHOULDER_IDX] = max(
                    joint_severity[LEFT_SHOULDER_IDX],
                    shoulder_severity_for_side("left", fatigue_flag, fatigue_progress_flag, extreme_fatigue),
                )
                joint_severity[RIGHT_SHOULDER_IDX] = max(
                    joint_severity[RIGHT_SHOULDER_IDX],
                    shoulder_severity_for_side("right", fatigue_flag, fatigue_progress_flag, extreme_fatigue),
                )

                joint_severity[LEFT_ELBOW_IDX] = max(
                    joint_severity[LEFT_ELBOW_IDX],
                    elbow_severity_for_side("left", elbow_fatigue_flag, elbow_fatigue_progress_flag),
                )
                joint_severity[RIGHT_ELBOW_IDX] = max(
                    joint_severity[RIGHT_ELBOW_IDX],
                    elbow_severity_for_side("right", elbow_fatigue_flag, elbow_fatigue_progress_flag),
                )

                trunk_sev = trunk_severity_from_comp(trunk_lat_comp, trunk_flex_comp)
                for idx in TRUNK_INDICES:
                    joint_severity[idx] = max(joint_severity[idx], trunk_sev)

                # Save last severity for side-only frames
                joint_severity_last = joint_severity

                def norm_clip(val, max_val):
                    if val is None:
                        return 0.0
                    r = float(val) / float(max_val)
                    return max(0.0, min(1.0, r))

                shoulder_side_scores = {}
                for side in ("left", "right"):
                    rom_score = norm_clip(drop_pct[side], 10.0)
                    vel_score = norm_clip(vel_loss[side], 25.0)

                    if extreme_fatigue[side]:
                        stage_score = 1.0
                    elif fatigue_progress_flag[side]:
                        stage_score = 0.6
                    elif fatigue_flag[side]:
                        stage_score = 0.3
                    else:
                        stage_score = 0.0

                    shoulder_side_scores[side] = (0.40 * vel_score + 0.30 * rom_score + 0.30 * stage_score)
                shoulder_score = max(shoulder_side_scores["left"], shoulder_side_scores["right"])

                lat_mag_score = 0.0
                if (trunk_lat_delta_mean is not None) and (trunk_lat_tracker.angle_delta_deg > 0):
                    lat_mag = abs(trunk_lat_delta_mean) / trunk_lat_tracker.angle_delta_deg
                    lat_mag_score = max(0.0, min(1.0, lat_mag / 2.0))

                lat_flag_score = 1.0 if trunk_lat_comp else 0.0
                trunk_lat_score = 0.7 * lat_mag_score + 0.3 * lat_flag_score

                flex_mag_score = 0.0
                if (trunk_flex_delta_mean is not None) and (trunk_flex_tracker.angle_delta_deg > 0):
                    flex_mag = abs(trunk_flex_delta_mean) / trunk_flex_tracker.angle_delta_deg
                    flex_mag_score = max(0.0, min(1.0, flex_mag / 2.0))

                flex_flag_score = 1.0 if trunk_flex_comp else 0.0
                trunk_flex_score = 0.7 * flex_mag_score + 0.3 * flex_flag_score

                trunk_score = max(trunk_lat_score, trunk_flex_score)

                elbow_side_scores = {}
                for side in ("left", "right"):
                    elb_rom_score = norm_clip(elbow_drop_pct[side], 10.0)
                    elb_vel_score = norm_clip(elbow_vel_loss[side], 25.0)

                    if elbow_fatigue_progress_flag[side]:
                        elb_stage = 0.6
                    elif elbow_fatigue_flag[side]:
                        elb_stage = 0.3
                    else:
                        elb_stage = 0.0

                    elbow_side_scores[side] = (0.40 * elb_vel_score + 0.30 * elb_rom_score + 0.30 * elb_stage)
                elbow_score = max(elbow_side_scores["left"], elbow_side_scores["right"])

                upper_limb_score = 0.7 * shoulder_score + 0.3 * elbow_score
                raw_F = _clip01(0.65 * upper_limb_score + 0.35 * trunk_score)

                resting = is_resting_from_vel(ang_velocity, elbow_ang_velocity, vel_thresh_deg_s=15.0)
                _ = fatigue_smoother_ui.update(raw_F, is_resting=resting)
                F_avatar = fatigue_smoother_avatar.update(raw_F, is_resting=resting)

                # -------------------- STICKY: health never goes up --------------------
                F_sticky = max(F_sticky, float(F_avatar))
                F = F_sticky

                new_stage = 0
                if F >= F_STOP:
                    new_stage = 3
                elif F >= F_FAT:
                    new_stage = 2
                elif F >= F_WARN:
                    new_stage = 1

                if avatar_enabled and avatar_ready and avatar is not None and (new_stage > stage_idx):
                    if new_stage == 1:
                        avatar.speak_async("Fatigue increasing. Try to maintain balance.")
                    elif new_stage == 2:
                        avatar.speak_async("High fatigue detected.")
                    elif new_stage == 3:
                        avatar.speak_async("Extreme fatigue detected.")
                    stage_idx = new_stage

                # Health bar only when avatar enabled
                if avatar_enabled:
                    draw_health_bar(rgb_frame, F_bar=F, x=10, y=55, w=360, h=18, label="Health")

                # Avatar ON/OFF indicator
                cv2.putText(
                    rgb_frame,
                    f"Avatar: {'ON' if avatar_enabled else 'OFF'} (press A)",
                    (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    2,
                )
                cv2.putText(
                    rgb_frame,
                    f"Avatar: {'ON' if avatar_enabled else 'OFF'} (press A)",
                    (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )

                # -------------------- FRONT POSE DRAWING --------------------
                if results_front.pose_landmarks:
                    landmark_spec = DrawingSpec(color=(50, 50, 50), thickness=1, circle_radius=1)

                    if not avatar_enabled:
                        neutral = DrawingSpec(color=(80, 80, 80), thickness=2, circle_radius=0)
                        connection_drawing_spec = {conn: neutral for conn in mp_pose.POSE_CONNECTIONS}
                    else:
                        connection_drawing_spec = {}
                        for conn in mp_pose.POSE_CONNECTIONS:
                            a, b = conn
                            sev = max(joint_severity[a], joint_severity[b])
                            color = severity_to_color(sev)
                            thickness = 2 + sev
                            connection_drawing_spec[conn] = DrawingSpec(color=color, thickness=thickness, circle_radius=0)

                    mp_drawing.draw_landmarks(
                        rgb_frame,
                        results_front.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=landmark_spec,
                        connection_drawing_spec=connection_drawing_spec,
                    )

                # -------------------- SIDE DRAWING --------------------
                if frame_side is not None:
                    draw_side_right_only(
                        frame_side,
                        results_side,
                        joint_severity=(joint_severity if avatar_enabled else None),
                        trunk_flex_angle=trunk_flex_angle,
                        trunk_flex_base=trunk_flex_base,
                        trunk_flex_comp=trunk_flex_comp,
                        trunk_flex_delta_mean=trunk_flex_delta_mean,
                        trunk_flex_sd_ratio=trunk_flex_sd_ratio,
                    )

                # -------------------- Avatar overlay --------------------
                if avatar_enabled and avatar_ready and avatar is not None:
                    avatar_frame = avatar.get_frame()
                    if avatar_frame is not None:
                        AVATAR_W, AVATAR_H = 120, 120
                        PAD = 10

                        avatar_small = cv2.resize(
                            avatar_frame, (AVATAR_W, AVATAR_H), interpolation=cv2.INTER_AREA
                        )

                        h0, w0 = rgb_frame.shape[:2]
                        x0 = max(0, w0 - AVATAR_W - PAD)
                        y0 = max(0, h0 - AVATAR_H - PAD)

                        roi = rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W]

                        if avatar_small.shape[2] == 4:
                            alpha = avatar_small[:, :, 3].astype(np.float32) / 255.0
                            alpha = alpha[..., None]

                            fg = avatar_small[:, :, :3].astype(np.float32)
                            bg = roi.astype(np.float32)

                            blended = fg * alpha + bg * (1.0 - alpha)
                            rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W] = blended.astype(np.uint8)
                        else:
                            rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W] = avatar_small

                # -------------------- Rep count text --------------------
                rep_txt = f"Reps  L:{rep_counts['left']}  R:{rep_counts['right']}"
                (font_w, _), _ = cv2.getTextSize(rep_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)

                pad = 10
                x_rep = w_f - font_w - pad
                y_rep = 35

                cv2.putText(rgb_frame, rep_txt, (x_rep, y_rep),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3)
                cv2.putText(rgb_frame, rep_txt, (x_rep, y_rep),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

                # -------------------- Show windows --------------------
                front_show = cv2.resize(rgb_frame, (FRONT_DISPLAY_W, FRONT_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                cv2.imshow(WIN_FRONT, front_show)

                if frame_side is not None:
                    side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                    cv2.imshow(WIN_SIDE, side_show)

                key = cv2.waitKey(1) & 0xFF

                # Toggle avatar (runtime) + fatigue coloring
                if key in (ord("a"), ord("A")):
                    avatar_enabled = not avatar_enabled
                    print(f"[ui] Avatar {'ENABLED' if avatar_enabled else 'DISABLED'}")
                    if not avatar_enabled:
                        avatar_init_time = None
                    elif avatar_enabled and (not avatar_ready):
                        avatar_init_time = time.time()

                if key in (27, ord("q")):
                    break

                # -------------------- Logging --------------------
                if excel_logger is not None:
                    excel_logger.log(
                        t_now_s=now,
                        rep_count_shoulder_L=rep_counts["left"],
                        rep_count_shoulder_R=rep_counts["right"],
                        rep_event_shoulder_L=rep_event["left"],
                        rep_event_shoulder_R=rep_event["right"],
                        shoulder_abduction_deg_L=abduction_angles["left"],
                        shoulder_abduction_deg_R=abduction_angles["right"],
                        shoulder_baseline_rom_L=baseline_val["left"],
                        shoulder_baseline_rom_R=baseline_val["right"],
                        shoulder_current_rom_L=current_val["left"],
                        shoulder_current_rom_R=current_val["right"],
                        shoulder_fatigue_flag_L=fatigue_flag["left"],
                        shoulder_fatigue_flag_R=fatigue_flag["right"],

                        elbow_abduction_deg_L=elbow_angles["left"],
                        elbow_abduction_deg_R=elbow_angles["right"],
                        elbow_baseline_rom_L=elbow_baseline_val["left"],
                        elbow_baseline_rom_R=elbow_baseline_val["right"],
                        elbow_current_rom_L=elbow_current_val["left"],
                        elbow_current_rom_R=elbow_current_val["right"],
                        elbow_fatigue_flag_L=elbow_fatigue_flag["left"],
                        elbow_fatigue_flag_R=elbow_fatigue_flag["right"],

                        trunk_lat_angle_deg=trunk_lat_angle,
                        trunk_lat_base_deg=trunk_lat_base,
                        trunk_lat_comp_flag=trunk_lat_comp,
                        trunk_lat_delta_mean_deg=trunk_lat_delta_mean,
                        trunk_lat_sd_ratio=trunk_lat_sd_ratio,
                        trunk_lat_score=trunk_lat_score,

                        # -------- SIDE trunk (flex/ext) --------
                        trunk_flex_angle_deg=trunk_flex_angle,
                        trunk_flex_base_deg=trunk_flex_base,
                        trunk_flex_comp_flag=trunk_flex_comp,
                        trunk_flex_delta_mean_deg=trunk_flex_delta_mean,
                        trunk_flex_sd_ratio=trunk_flex_sd_ratio,
                        trunk_flex_score=trunk_flex_score,
                        trunk_score=trunk_score,
                        final_fatigue_score=F,
                    )

        finally:
            pose_front.close()
            pose_side.close()
            cap_side.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    main(avatar_enabled=(not args.no_avatar))
