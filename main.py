

import time
import os
import json
import platform
import cv2  # pyright: ignore
import numpy as np
import depthai as dai  # pyright: ignore
from mediapipe import solutions as mp_solutions  # pyright: ignore

from shoulder_module import ShoulderTracker
from elbow_module import ElbowTracker
from trunk_module import TrunkTracker                # FRONT VIEW: lateral lean
from trunk_flex_module import TrunkFlexTracker       # SIDE VIEW: flex/ext (webcam)

mp_pose = mp_solutions.pose
mp_drawing = mp_solutions.drawing_utils
DrawingSpec = mp_drawing.DrawingSpec

# Global landmark groups 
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


# ---------- Sound helper ----------
def play_buzzer():
    wav_path = "buzzer.wav"
    if not os.path.exists(wav_path):
        print("\a")
        return

    system = platform.system()
    if system == "Darwin":  # macOS
        os.system(f"afplay '{wav_path}' &")
    elif system == "Windows":
        import winsound
        winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    else:
        if os.system(f"aplay '{wav_path}' >/dev/null 2>&1 &") != 0:
            os.system(f"paplay '{wav_path}' >/dev/null 2>&1 &")


#Fatigue severity & color helpers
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


# POC: Fatigue -> Avatar state
class AvatarStateMachine:
    """
    Small hysteresis + persistence state machine to avoid flicker.
    Uses fatigue F in [0..1].

    States: OK, WARN, FATIGUED, STOP
    """
    def __init__(self, persist_s: float = 0.6):
        self.state = "OK"
        self.persist_s = persist_s
        self._pending = None
        self._pending_since = None

        # Enter thresholds
        self.warn_enter = 0.45
        self.fat_enter = 0.65
        self.stop_enter = 0.80

        # Exit thresholds (hysteresis)
        self.warn_exit = 0.40
        self.fat_exit = 0.60
        self.stop_exit = 0.75

    def _target(self, F: float) -> str:
        s = self.state
        if s == "OK":
            if F >= self.stop_enter:
                return "STOP"
            if F >= self.fat_enter:
                return "FATIGUED"
            if F >= self.warn_enter:
                return "WARN"
            return "OK"

        if s == "WARN":
            if F >= self.stop_enter:
                return "STOP"
            if F >= self.fat_enter:
                return "FATIGUED"
            if F < self.warn_exit:
                return "OK"
            return "WARN"

        if s == "FATIGUED":
            if F >= self.stop_enter:
                return "STOP"
            if F < self.fat_exit:
                return "WARN"
            return "FATIGUED"

        if s == "STOP":
            if F < self.stop_exit:
                return "FATIGUED"
            return "STOP"

        return "OK"

    def update(self, F: float, now: float) -> tuple[str, bool]:
        tgt = self._target(F)

        if tgt == self.state:
            self._pending = None
            self._pending_since = None
            return self.state, False

        if self._pending != tgt:
            self._pending = tgt
            self._pending_since = now
            return self.state, False

        assert self._pending_since is not None
        if now - self._pending_since >= self.persist_s:
            self.state = tgt
            self._pending = None
            self._pending_since = None
            return self.state, True

        return self.state, False


def atomic_write_json(path: str, payload: dict) -> None:
    """
    Atomic write so the WS process never reads half-written JSON.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


# ---------- Depth helpers ----------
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


#  Kalman filter (depth z only, meters)
class KalmanDepth1D_M:
    """Constant-velocity Kalman filter for depth z in meters. State x=[z, vz]^T."""

    def __init__(self, z0_m: float = 0.0):
        self.x = np.array([[z0_m], [0.0]], dtype=np.float32)  # z (m), vz (m/s)
        self.P = np.eye(2, dtype=np.float32) * 1.0

        self.q_z = 5e-5
        self.q_v = 2e-4
        self.r_base = 5e-4
        self.last_t: float | None = None

    def predict(self, dt: float) -> None:
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float32)
        Q = np.array([[self.q_z, 0.0], [0.0, self.q_v]], dtype=np.float32) * max(dt, 1e-3)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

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


#Intrinsics + backprojection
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


# Side drawing helper (RIGHT-only, colored by severity) 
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
    # slightly smaller font vs original
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FS = 0.70
    TH = 2

    # text overlays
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

    # right-only skeleton
    if results_side is None or not results_side.pose_landmarks:
        return

    # landmarks: right visible, others invisible
    landmark_drawing_spec_side = {}
    for idx in range(NUM_LM):
        if idx in RIGHT_SET:
            landmark_drawing_spec_side[idx] = DrawingSpec(color=(50, 50, 50), thickness=1, circle_radius=2)
        else:
            landmark_drawing_spec_side[idx] = DrawingSpec(color=(0, 0, 0), thickness=0, circle_radius=0)

    # right-right connections only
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


def main():
    start_time: float | None = None
    shoulder_tracker: ShoulderTracker | None = None
    elbow_tracker: ElbowTracker | None = None
    trunk_lat_tracker: TrunkTracker | None = None
    trunk_flex_tracker: TrunkFlexTracker | None = None

    prev_shoulder_fatigue = {"left": False, "right": False}

    # POC: avatar state machine + json output throttle
    avatar_fsm = AvatarStateMachine(persist_s=0.6)
    FATIGUE_FILE = os.path.join(os.path.dirname(__file__), "fatigue.json")
    last_fatigue_write = 0.0
    FATIGUE_WRITE_HZ = 10.0  # 10 Hz is plenty

    # Side camera (webcam) on RIGHT side
    cap_side = cv2.VideoCapture(1)  # change index if needed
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

    # Depth indices (for metric_points on front)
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

    # Keep display reasonable; huge upscales can starve side cam processing
    FRONT_DISPLAY_W, FRONT_DISPLAY_H = 1920, 1080
    SIDE_DISPLAY_W, SIDE_DISPLAY_H = 960, 540

    # Side cached each loop
    frame_side = None
    results_side = None
    lm_side = None
    trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
    trunk_flex_comp = False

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

                # 1) SIDE CAM ALWAYS (grab latest to avoid stale buffering)
                cap_side.grab()
                ret_s, frame_side = cap_side.retrieve()

                if ret_s and frame_side is not None:
                    side_rgb = cv2.cvtColor(frame_side, cv2.COLOR_BGR2RGB)
                    results_side = pose_side.process(side_rgb)
                    lm_side = results_side.pose_landmarks.landmark if results_side.pose_landmarks else None

                    if start_time is not None and trunk_flex_tracker is not None:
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

                # 2) OAK FRAME (drives front processing)
                msg = q_rgbd.tryGet()
                if msg is None:
                    # Show side even when OAK misses
                    if frame_side is not None:
                        draw_side_right_only(
                            frame_side,
                            results_side,
                            joint_severity=None,
                            trunk_flex_angle=trunk_flex_angle,
                            trunk_flex_base=trunk_flex_base,
                            trunk_flex_comp=trunk_flex_comp,
                            trunk_flex_delta_mean=trunk_flex_delta_mean,
                            trunk_flex_sd_ratio=trunk_flex_sd_ratio,
                        )
                        side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                        cv2.imshow(WIN_SIDE, side_show)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    continue

                # FIRST RGBD frame: initialize trackers with aligned start_time
                if start_time is None:
                    start_time = now
                    shoulder_tracker = ShoulderTracker(start_time)
                    elbow_tracker = ElbowTracker(start_time)
                    trunk_lat_tracker = TrunkTracker(start_time)
                    trunk_flex_tracker = TrunkFlexTracker(start_time)
                    print("[init] start_time set on first RGBD frame")

                    # align side baseline immediately using current lm_side
                    (
                        trunk_flex_angle,
                        trunk_flex_base,
                        trunk_flex_comp,
                        trunk_flex_delta_mean,
                        trunk_flex_sd_ratio,
                    ) = trunk_flex_tracker.update(lm_side)

                assert start_time is not None
                assert shoulder_tracker is not None
                assert elbow_tracker is not None
                assert trunk_lat_tracker is not None
                assert trunk_flex_tracker is not None

                # Extract frames
                rgb_msg = msg.getRGBFrame()
                rgb_frame = rgb_msg.getCvFrame() if hasattr(rgb_msg, "getCvFrame") else rgb_msg

                depth_msg = msg.getDepthFrame()
                depth = depth_msg.getFrame() if hasattr(depth_msg, "getFrame") else depth_msg

                h, w = rgb_frame.shape[:2]

                # Best-effort intrinsics
                if intrinsics_K is None:
                    intrinsics_K = try_get_intrinsics_from_start_handle(start_handle, w, h)

                if now - last_print > 2.0:
                    print(
                        "RGB:", rgb_frame.shape,
                        "DEPTH:", depth.shape,
                        "dtype:", depth.dtype,
                        "K:", "OK" if intrinsics_K is not None else "None",
                        "elapsed:", f"{(now - start_time):.2f}s",
                        "| SIDE:",
                        cap_side.get(cv2.CAP_PROP_FRAME_WIDTH),
                        cap_side.get(cv2.CAP_PROP_FRAME_HEIGHT),
                        cap_side.get(cv2.CAP_PROP_FPS),
                    )
                    last_print = now

                # FRONT view pose (OAK RGB) 
                rgb_for_mp = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
                results_front = pose_front.process(rgb_for_mp)
                lm_front = results_front.pose_landmarks.landmark if results_front.pose_landmarks else None

                # Build metric_points dict[idx] = [X,Y,Z] meters (optional) 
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

                # ShoulderTracker (front, uses metric_points if available)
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
                ) = shoulder_tracker.process_front_landmarks(
                    lm_front,
                    rgb_frame.shape,
                    metric_points=metric_points if len(metric_points) > 0 else None,
                )

                # ElbowTracker (front, 2D only)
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

                # Trunk lateral (front)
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

                # ---- buzzer on first onset (shoulders only) ----
                for side in ("left", "right"):
                    if fatigue_flag[side] and not prev_shoulder_fatigue[side]:
                        print(f"[{side}] Shoulder fatigue detected -> BUZZER")
                        play_buzzer()
                    prev_shoulder_fatigue[side] = fatigue_flag[side]

                # ---- GLOBAL JOINT SEVERITY MAP (shoulder + elbow + trunk) ----
                joint_severity = [0] * NUM_LM

                # shoulders
                joint_severity[LEFT_SHOULDER_IDX] = max(
                    joint_severity[LEFT_SHOULDER_IDX],
                    shoulder_severity_for_side("left", fatigue_flag, fatigue_progress_flag, extreme_fatigue),
                )
                joint_severity[RIGHT_SHOULDER_IDX] = max(
                    joint_severity[RIGHT_SHOULDER_IDX],
                    shoulder_severity_for_side("right", fatigue_flag, fatigue_progress_flag, extreme_fatigue),
                )

                # elbows
                joint_severity[LEFT_ELBOW_IDX] = max(
                    joint_severity[LEFT_ELBOW_IDX],
                    elbow_severity_for_side("left", elbow_fatigue_flag, elbow_fatigue_progress_flag),
                )
                joint_severity[RIGHT_ELBOW_IDX] = max(
                    joint_severity[RIGHT_ELBOW_IDX],
                    elbow_severity_for_side("right", elbow_fatigue_flag, elbow_fatigue_progress_flag),
                )

                # trunk
                trunk_sev = trunk_severity_from_comp(trunk_lat_comp, trunk_flex_comp)
                for idx in TRUNK_INDICES:
                    joint_severity[idx] = max(joint_severity[idx], trunk_sev)

                # ---- Overall fatigue/health (shoulders + trunk only; same as your pattern) ----
                def norm_clip(val, max_val):
                    if val is None:
                        return 0.0
                    r = float(val) / float(max_val)
                    return max(0.0, min(1.0, r))

                shoulder_side_scores = {}
                for side in ("left", "right"):
                    rom_score = norm_clip(drop_pct[side], 20.0)
                    vel_score = norm_clip(vel_loss[side], 40.0)

                    if extreme_fatigue[side]:
                        stage_score = 1.0
                    elif fatigue_progress_flag[side]:
                        stage_score = 0.6
                    elif fatigue_flag[side]:
                        stage_score = 0.3
                    else:
                        stage_score = 0.0

                    shoulder_side_scores[side] = (0.50 * vel_score + 0.35 * rom_score + 0.15 * stage_score)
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

                F = 0.6 * shoulder_score + 0.4 * trunk_score
                F = max(0.0, min(1.0, F))
                health = 1.0 - F

                # POC: write fatigue.json
                avatar_state, _changed = avatar_fsm.update(F, now)
                # throttle writes to reduce disk churn
                if (now - last_fatigue_write) >= (1.0 / FATIGUE_WRITE_HZ):
                    payload = {
                        "fatigue": float(F),          # in [0..1]
                        "health": float(health),      # optional
                        "state": avatar_state,        # OK | WARN | FATIGUED | STOP
                        "ts": float(now),
                    }
                    try:
                        atomic_write_json(FATIGUE_FILE, payload)
                    except Exception as e:
                        # don't kill the pipeline if disk write fails
                        if (now - last_print) > 2.0:
                            print("[warn] failed to write fatigue.json:", e)
                    last_fatigue_write = now

                # ==========================================================
                # 3) FRONT WRITINGS (restored, slightly smaller)
                # ==========================================================
                FONT = cv2.FONT_HERSHEY_SIMPLEX
                elapsed = time.time() - start_time
                h_f, w_f = rgb_frame.shape[:2]

                # Baseline countdown
                if elapsed < 5:
                    msg_txt = f"Starting baseline in {5 - int(elapsed)}s..."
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

                # Shoulder/Elbow blocks
                x_left = 10
                x_right = max(10, w_f // 2 + 20)
                y_left = 120
                y_right = 120
                line_h = 22
                FS = 0.55
                TH = 2

                def draw_shoulder_block(side, label, x, y):
                    if abduction_angles[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Abd: {abduction_angles[side]:5.1f} deg", (x, y),
                                    FONT, FS, (0, 150, 0), TH)
                        y += line_h
                    if baseline_val[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Base ROM: {baseline_val[side]:4.1f}", (x, y),
                                    FONT, FS, (150, 150, 0), TH)
                        y += line_h
                    if current_val[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Cur ROM: {current_val[side]:4.1f}", (x, y),
                                    FONT, FS, (20, 20, 20), TH)
                        y += line_h
                    if drop_pct[side] is not None:
                        cv2.putText(rgb_frame, f"{label} ROM Drop: {drop_pct[side]:4.1f}%", (x, y),
                                    FONT, FS, (0, 100, 200), TH)
                        y += line_h

                    cv2.putText(
                        rgb_frame,
                        f"{label} Base reps: {baseline_counts[side]}/{shoulder_tracker.BASELINE_REPS}",
                        (x, y),
                        FONT,
                        FS,
                        (0, 140, 255),
                        TH,
                    )
                    y += line_h

                    if ang_velocity[side] is not None:
                        cv2.putText(rgb_frame, f"{label} AngVel: {ang_velocity[side]:6.1f} deg/s", (x, y),
                                    FONT, FS, (200, 0, 200), TH)
                        y += line_h
                    if vel_loss[side] is not None:
                        cv2.putText(rgb_frame, f"{label} VelLoss: {vel_loss[side]:4.1f}%", (x, y),
                                    FONT, FS, (100, 0, 200), TH)
                        y += line_h

                    if fatigue_flag[side] and not fatigue_progress_flag[side]:
                        cv2.putText(rgb_frame, f"{label} Fatigue building...", (x, y),
                                    FONT, FS, (0, 200, 200), TH)
                        y += line_h
                    if fatigue_progress_flag[side]:
                        cv2.putText(rgb_frame, f"{label} Fatigue worsening...", (x, y),
                                    FONT, FS, (0, 140, 255), TH)
                        y += line_h
                    if extreme_fatigue[side]:
                        cv2.putText(rgb_frame, f"{label} Extreme posture", (x, y),
                                    FONT, FS, (0, 0, 180), TH)
                        y += line_h
                    return y

                def draw_elbow_block(side, label, x, y):
                    if elbow_angles[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb: {elbow_angles[side]:5.1f} deg", (x, y),
                                    FONT, FS, (40, 40, 40), TH)
                        y += line_h
                    if elbow_baseline_val[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb Base ROM: {elbow_baseline_val[side]:4.1f}", (x, y),
                                    FONT, FS, (150, 150, 0), TH)
                        y += line_h
                    if elbow_current_val[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb Cur ROM: {elbow_current_val[side]:4.1f}", (x, y),
                                    FONT, FS, (20, 20, 20), TH)
                        y += line_h
                    if elbow_drop_pct[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb ROM Drop: {elbow_drop_pct[side]:4.1f}%", (x, y),
                                    FONT, FS, (0, 100, 200), TH)
                        y += line_h

                    cv2.putText(
                        rgb_frame,
                        f"{label} Elb Base reps: {elbow_baseline_counts[side]}/{elbow_tracker.BASELINE_REPS}",
                        (x, y),
                        FONT,
                        FS,
                        (0, 140, 255),
                        TH,
                    )
                    y += line_h

                    if elbow_ang_velocity[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb AngVel: {elbow_ang_velocity[side]:6.1f} deg/s", (x, y),
                                    FONT, FS, (200, 0, 200), TH)
                        y += line_h
                    if elbow_vel_loss[side] is not None:
                        cv2.putText(rgb_frame, f"{label} Elb VelLoss: {elbow_vel_loss[side]:4.1f}%", (x, y),
                                    FONT, FS, (100, 0, 200), TH)
                        y += line_h

                    if elbow_fatigue_flag[side] and not elbow_fatigue_progress_flag[side]:
                        cv2.putText(rgb_frame, f"{label} Elb fatigue building...", (x, y),
                                    FONT, FS, (0, 200, 200), TH)
                        y += line_h
                    if elbow_fatigue_progress_flag[side]:
                        cv2.putText(rgb_frame, f"{label} Elb fatigue worsening...", (x, y),
                                    FONT, FS, (0, 140, 255), TH)
                        y += line_h
                    return y

                yL = draw_shoulder_block("left", "L", x_left, y_left)
                yR = draw_shoulder_block("right", "R", x_right, y_right)
                draw_elbow_block("left", "L", x_left, yL + 10)
                draw_elbow_block("right", "R", x_right, yR + 10)

                # Trunk lateral overlay (front)
                y_trunk = h_f - 70
                x_trunk = 10
                if trunk_lat_angle is not None and trunk_lat_base is not None:
                    cv2.putText(
                        rgb_frame,
                        f"Lat trunk: {trunk_lat_angle:4.1f} deg (base {trunk_lat_base:4.1f})",
                        (x_trunk, y_trunk),
                        FONT,
                        0.60,
                        (0, 0, 0),
                        2,
                    )
                    y_trunk += 22
                if trunk_lat_delta_mean is not None and trunk_lat_sd_ratio is not None:
                    cv2.putText(
                        rgb_frame,
                        f"Lat mean: {abs(trunk_lat_delta_mean):4.1f}  SD ratio: {trunk_lat_sd_ratio:4.2f}",
                        (x_trunk, y_trunk),
                        FONT,
                        0.60,
                        (0, 0, 0),
                        2,
                    )
                    y_trunk += 22
                if trunk_lat_comp:
                    cv2.putText(
                        rgb_frame,
                        "Trunk comp: lateral lean",
                        (x_trunk, y_trunk),
                        FONT,
                        0.65,
                        (0, 0, 200),
                        2,
                    )

                # ---------- DRAW LANDMARKS ON FRONT VIEW (per-connection severity) ----------
                if results_front.pose_landmarks:
                    landmark_spec = DrawingSpec(color=(50, 50, 50), thickness=1, circle_radius=1)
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

                # ==========================================================
                # 4) SIDE WRITINGS + RIGHT-only skeleton (restored)
                # ==========================================================
                if frame_side is not None:
                    draw_side_right_only(
                        frame_side,
                        results_side,
                        joint_severity=joint_severity,
                        trunk_flex_angle=trunk_flex_angle,
                        trunk_flex_base=trunk_flex_base,
                        trunk_flex_comp=trunk_flex_comp,
                        trunk_flex_delta_mean=trunk_flex_delta_mean,
                        trunk_flex_sd_ratio=trunk_flex_sd_ratio,
                    )

                # SHOW (resize frames for display)
                front_show = cv2.resize(rgb_frame, (FRONT_DISPLAY_W, FRONT_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                cv2.imshow(WIN_FRONT, front_show)

                if frame_side is not None:
                    side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                    cv2.imshow(WIN_SIDE, side_show)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

        finally:
            pose_front.close()
            pose_side.close()
            cap_side.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
