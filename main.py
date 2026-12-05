import time
import os
from collections import deque
import json
import math
import platform
import argparse
import contextlib

import cv2  # pyright: ignore
import numpy as np
from mediapipe import solutions as mp_solutions  # pyright: ignore

try:
    import depthai as dai  # pyright: ignore
except ImportError:  # --camera laptop does not need depthai installed
    dai = None

from logger import ExcelLoggerConfig, ExcelLogger
from rep_logger import RepLogger
from shoulder_module import ShoulderTracker
from elbow_module import ElbowTracker
from trunk_module import TrunkTracker                # FRONT VIEW: lateral lean
from trunk_flex_module import TrunkFlexTracker       # SIDE VIEW: flex/ext (webcam)
from avatar_rendered import AvatarRenderer
from lower_body_module import SquatTracker
from lower_body_side_module import SideLowerBody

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
    p.add_argument(
        "--condition",
        choices=("baseline", "bar", "avatar"),
        default=None,
        help="Experiment condition. Sets everything else for you, so a session "
             "cannot be run with the wrong combination of flags:\n"
             "  baseline  avatar demonstrates and paces; nothing reports fatigue\n"
             "  bar       the same avatar, plus the health bar\n"
             "  avatar    fatigue-adaptive avatar (posture + breathing), no bar\n"
             "Spoken prompts are off in all three: they are a fatigue-driven "
             "channel of their own, and leaving them in would mean baseline "
             "was not really a baseline. The condition is written into the log "
             "filename and into every row",
    )
    p.add_argument(
        "--speak",
        action="store_true",
        help="Let the avatar speak the fatigue prompts even in a --condition "
             "run. Off by default: the prompts fire off the fatigue score, so "
             "leaving them on means the baseline condition still reports "
             "fatigue by voice and is no longer a baseline. The stages advance "
             "and are logged either way -- this only controls the voice",
    )
    p.add_argument(
        "--participant",
        default="",
        help="Participant id, written into the per-rep file and its filename",
    )
    p.add_argument(
        "--max-reps",
        type=int,
        default=0,
        help="Stop the session after this many participant reps (0 = no limit)",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="Stop the session after this many minutes of tracking (0 = no limit)",
    )
    p.add_argument(
        "--fatigue-avatar",
        action="store_true",
        help="Serve the live fatigue avatar page and stream the fatigue score "
             "to it. The avatar's posture then mirrors the participant's "
             "fatigue. Rep tempo is unaffected -- fatigue only sets a blend "
             "weight between two clips of identical length",
    )
    p.add_argument(
        "--aura",
        action="store_true",
        help="Draw a glow around the avatar that grows with fatigue. Off by "
             "default: a coloured indicator attached to a body is closer to "
             "the energy bar than to a bodily cue, so it blurs the difference "
             "between the two conditions",
    )
    p.add_argument(
        "--bell-reps",
        type=int,
        default=5,
        help="Reps the pacing bell sounds for at the start of the set. It is "
             "there to hand the participant the tempo, so it stops once they "
             "have it; a bell still ticking later would be pacing them for the "
             "whole session. 0 disables it (default: 5)",
    )
    p.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open the OpenCV camera windows. Useful with "
             "--fatigue-avatar on a single screen, where the preview windows "
             "and the avatar window show the same feed twice. Quit with "
             "ctrl-c, since the q key needs a window to receive it",
    )
    p.add_argument(
        "--camera",
        choices=("oak", "laptop"),
        default="oak",
        help="Front camera source. 'oak' uses the OAK-D RGBD pipeline; "
             "'laptop' uses a plain webcam and estimates 3D joints from "
             "MediaPipe instead of depth (default: oak)",
    )
    p.add_argument(
        "--front-index",
        type=int,
        default=0,
        help="Webcam index for the front camera when --camera laptop "
             "(default: 0)",
    )
    p.add_argument(
        "--side-index",
        type=int,
        default=1,
        help="Webcam index for the side camera (default: 1)",
    )
    p.add_argument(
        "--side-rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Rotate the side camera image clockwise by this many degrees "
             "before anything looks at it. LEAVE THIS AT 0 for an iPhone on "
             "Continuity Camera: it always delivers an upright 1920x1080 "
             "landscape frame however the phone is physically stood, so "
             "rotating the phone gains no vertical field of view and passing "
             "90 here only turns a correct picture on its side. Present for "
             "other side cameras that do stream rotated (default: 0)",
    )
    p.add_argument(
        "--no-side",
        action="store_true",
        help="Disable the side camera. Trunk flexion/extension is measured "
             "from the side view, so it is skipped when this is set",
    )
    p.add_argument(
        "--no-squat",
        action="store_true",
        help="Stop the avatar demonstrating squats; it just stands and speaks",
    )
    p.add_argument(
        "--demo-reps",
        type=int,
        default=5,
        help="Reps the avatar demonstrates before standing down. The "
             "participant carries on alone from there, and the fatigue "
             "baseline is taken from their first self-paced reps -- pacing "
             "them the whole way would leave no room to slow down, which is "
             "the clearest fatigue signal there is. 0 keeps it squatting for "
             "the whole session (default: 5)",
    )
    p.add_argument(
        "--exercise",
        choices=("shoulder", "squat"),
        default="shoulder",
        help="Which joints drive the fatigue score. 'shoulder' keeps the "
             "original upper-limb weighting so earlier shoulder-press runs stay "
             "comparable; 'squat' scores from knee and hip. This only affects "
             "scoring -- the avatar demonstrates squats either way "
             "(default: shoulder)",
    )
    return p.parse_args()


# -------------------- Thresholds (single source of truth) --------------------
# Stage thresholds on the blended fatigue score.
#
# The score is a weighted mean of per-signal fractions of "fully fatigued",
# blended 0.75 squat / 0.25 trunk. Two consequences are easy to miss:
#
#   - The squat term alone caps at 0.75, so no SINGLE signal can reach STOP.
#     Velocity fully maxed reads 0.225, coupling 0.188. STOP therefore always
#     requires corroboration from more than one signal. That is defensible,
#     but it is a design choice, so it is written down rather than left to
#     fall out of the weights.
#   - They are compared against the UNSTICKY score, and must be held for
#     STAGE_HOLD_S before the stage advances. The sticky score only ever
#     rises, so testing it directly let one noisy rep latch a verdict for the
#     rest of the session.
F_WARN = 0.035
F_FAT = 0.12
F_STOP = 0.22

# How long the FIRST stage must be continuously earned before the avatar acts.
# Any frame dipping back below the threshold restarts the clock. Measured
# against a simulated participant who is not tiring at all: 3 s leaves a 42%
# chance of some false alarm in a 20-rep set and 12% of a false STOP, 6 s
# gives 12%/5%, and 10 s gives 2%/2% while still catching 98% of a genuinely
# fatiguing participant. Beyond 10 s real detection starts to suffer (90% at
# 15 s), so this sits at the knee of that curve -- roughly five reps.
STAGE_HOLD_S = 4.5

# Each stage after the first. Shorter on purpose: the first promotion is the
# one that has to prove itself against noise, and by the time it is earned
# there are already 10 s of evidence behind the reading. Stages also advance
# ONE at a time, so a participant who deteriorates fast still hears the warning
# and the high-fatigue cue rather than jumping straight to "extreme fatigue" --
# those intermediate prompts are the coaching the protocol runs on.
STAGE_STEP_S = 3.0

# ...but a stage also may not advance until the participant has had this many
# reps, at the avatar's demonstrated tempo, to actually respond to the previous
# cue. These are two different requirements: STAGE_STEP_S is how much evidence
# is needed, this is how much coaching time is needed, and the larger wins.
#
# Without it the cues ran together. The spoken prompts are 3.2 s, 2.1 s and
# 2.2 s long, so a 3 s step started the next one before the previous had
# finished and all three arrived as a single burst. Counting reps rather than
# seconds keeps the spacing meaningful if the tempo is changed.
STAGE_STEP_REPS = 3

# A stage may not advance if no rep has finished in this many rep-durations.
#
# The score is computed from the last three COMPLETED reps, so standing still
# changes nothing in it -- stop mid-set with a high score and it sits there
# indefinitely while the stages keep climbing on evidence the participant is no
# longer producing. Measured in the participant's own recent rep time rather
# than in seconds, so it scales with how fast they are actually working.
REP_IDLE_REPS = 2.0

# -------------------- Countdown gating --------------------
BASELINE_COUNTDOWN_S = 10.0

# -------------------- Avatar overlay --------------------
# Height of the avatar overlay as a fraction of the capture frame height.
# 1.0 == full height, anchored to the right edge. The render is a 9:16 portrait,
# so at full height it occupies roughly the right third of the width; that is
# the widest it can go without either distorting the aspect or cropping the
# body. Capped at the baked pack height at use, so values above what the pack
# holds just stop growing -- see PACK_SCALE in avatar_bake/common.py.
AVATAR_SCALE = 1.0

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
LEFT_KNEE_IDX = mp_pose.PoseLandmark.LEFT_KNEE.value
RIGHT_KNEE_IDX = mp_pose.PoseLandmark.RIGHT_KNEE.value
LEFT_HIP_IDX = mp_pose.PoseLandmark.LEFT_HIP.value
RIGHT_HIP_IDX = mp_pose.PoseLandmark.RIGHT_HIP.value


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

    The bar is scaled to F_STOP, not to 1.0, so it empties exactly when the
    last stage prompt fires. Scaling it to 1.0 -- as it used to -- put the
    colour and the stages on a 0..0.20 scale while the length used 0..1.00,
    five times wider. The bar was still 80% full at the moment the avatar
    announced extreme fatigue, so the colour swung all the way to red while
    the length barely moved.

    Everything above F_STOP shows as empty. That is deliberate: past the last
    threshold there is no further advice to give, and the alternative is a bar
    whose useful range is the first fifth of its length.

    The bar reads the fatigue score directly. It is deliberately NOT held back
    to the stage currently in force: the stages are the spoken prompts, which
    are heavily time-filtered before they fire, while the bar is the readout of
    the measurement itself. Tying the bar to the stage was tried and reverted --
    it made the bar report what the avatar had said rather than what the
    participant's movement actually showed.

    The consequence is that the bar can lead the voice: it may sit low while
    the avatar has not yet announced the matching stage, because the stage is
    still waiting out its hold. That is the honest ordering -- the measurement
    moves first and the prompt follows.
    """
    F_bar = _clip01(F_bar)
    scale = max(F_STOP, 1e-6)
    health = 1.0 - min(1.0, F_bar / scale)

    cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)

    for thr in (F_WARN, F_FAT, F_STOP):
        tx = x + int(w * (1.0 - min(1.0, thr / scale)))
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


# -------------------- Front camera sources --------------------
#
# The front view normally comes from the OAK-D, which supplies real depth and
# factory intrinsics. A plain laptop webcam supplies neither, so the two
# sources differ in how metric joint positions are recovered:
#
#   OAK     depth map + backprojection -> XYZ in camera space, true scale
#   laptop  MediaPipe pose_world_landmarks -> XYZ in metres, hip-centred
#
# Both give the same axis convention (x right, y down, z away from camera) and
# differ only by a translation, so joint *angles* -- which is all the fatigue
# trackers consume metric_points for -- come out equivalent. Absolute distance
# from the camera is not recoverable on the laptop path.


class FrontSource:
    """Common interface for the front camera."""

    has_depth = False
    label = "front"

    def is_running(self) -> bool:
        raise NotImplementedError

    def read(self):
        """Return (bgr_frame, depth_frame_or_None); (None, None) if not ready."""
        raise NotImplementedError

    def intrinsics(self, w: int, h: int):
        return None


class OakFrontSource(FrontSource):
    has_depth = True
    label = "OAK-D (RGBD)"

    def __init__(self, stack, size=(640, 400), fps: int = 30):
        if dai is None:
            raise RuntimeError(
                "depthai is not installed -- run with --camera laptop"
            )
        self.pipeline = stack.enter_context(dai.Pipeline())
        rgbd_node = self.pipeline.create(dai.node.RGBD).build(
            True,
            dai.node.StereoDepth.PresetMode.DEFAULT,
            size,
            fps,
        )
        self.q_rgbd = rgbd_node.rgbd.createOutputQueue(maxSize=4, blocking=False)

        # Pipeline.start() returns None in depthai v3; the calibration lives on
        # the device. Taking the handle from start()'s return value yields None,
        # so intrinsics come back None, so `metric_points` is never populated --
        # and every 3D measure (squat reps included) is silently unavailable for
        # the whole session while the 2D fallbacks keep logging happily.
        self.pipeline.start()
        try:
            self.start_handle = self.pipeline.getDefaultDevice()
        except Exception:
            self.start_handle = None
        self._warned_intrinsics = False

    def is_running(self) -> bool:
        return self.pipeline.isRunning()

    def read(self):
        msg = self.q_rgbd.tryGet()
        if msg is None:
            return None, None

        rgb_msg = msg.getRGBFrame()
        rgb = rgb_msg.getCvFrame() if hasattr(rgb_msg, "getCvFrame") else rgb_msg

        depth_msg = msg.getDepthFrame()
        depth = depth_msg.getFrame() if hasattr(depth_msg, "getFrame") else depth_msg
        return rgb, depth

    def intrinsics(self, w: int, h: int):
        K = try_get_intrinsics_from_start_handle(self.start_handle, w, h)
        if K is None and not self._warned_intrinsics:
            self._warned_intrinsics = True
            print("[error] could not read OAK calibration. Without it no 3D "
                  "joint positions can be computed, so squat reps and every "
                  "metric angle will stay empty for this session.")
        return K


class WebcamFrontSource(FrontSource):
    has_depth = False
    label = "laptop webcam"

    # No calibration is available for an arbitrary webcam, so intrinsics are
    # estimated from a nominal field of view. This only sets the scale of the
    # backprojection, which the laptop path does not use for metric points --
    # it is here so anything else asking for K still gets something sane.
    NOMINAL_HFOV_DEG = 60.0

    # cap.read() returning False once is normal; returning False forever means
    # the device is gone, and the loop would otherwise spin.
    MAX_CONSECUTIVE_FAILURES = 60

    def __init__(self, stack, index: int = 0, width: int = 1280,
                 height: int = 720, fps: int = 30):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                "could not open webcam at index %d -- try a different "
                "--front-index" % index
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        stack.callback(self.cap.release)

        self.label = "laptop webcam (index %d)" % index
        self._failures = 0

    def is_running(self) -> bool:
        return (self.cap.isOpened()
                and self._failures < self.MAX_CONSECUTIVE_FAILURES)

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures == self.MAX_CONSECUTIVE_FAILURES:
                print("[error] front webcam stopped returning frames")
            return None, None
        self._failures = 0
        return frame, None

    def intrinsics(self, w: int, h: int):
        f = (w * 0.5) / math.tan(math.radians(self.NOMINAL_HFOV_DEG) * 0.5)
        return np.array([[f, 0.0, w * 0.5],
                         [0.0, f, h * 0.5],
                         [0.0, 0.0, 1.0]], dtype=np.float32)


def make_front_source(stack, camera: str, front_index: int) -> FrontSource:
    if camera == "laptop":
        return WebcamFrontSource(stack, index=front_index)
    return OakFrontSource(stack)


def metric_points_from_world_landmarks(results, idxs) -> dict:
    """
    Metric joint positions for the laptop path.

    MediaPipe's world landmarks are already in metres and already temporally
    smoothed, so unlike the depth path these need no Kalman filtering -- the
    per-joint depth filter exists to clean up noisy/dropped depth samples,
    which do not occur here.
    """
    world = getattr(results, "pose_world_landmarks", None)
    if world is None:
        return {}

    out: dict[int, np.ndarray] = {}
    for idx in idxs:
        L = world.landmark[idx]
        if float(L.visibility) < 0.5:
            continue
        out[idx] = np.array([L.x, L.y, L.z], dtype=np.float32)
    return out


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


def main(
    avatar_enabled: bool = True,
    camera: str = "oak",
    front_index: int = 0,
    side_index: int = 1,
    side_rotate: int = 0,
    use_side: bool = True,
    exercise: str = "shoulder",
    avatar_squat: bool = True,
    demo_reps: int = 5,
    fatigue_avatar: bool = False,
    condition: str | None = None,
    participant: str = "",
    show_bar: bool = True,
    show_avatar: bool = True,
    speak_prompts: bool = True,
    speak: bool = False,
    max_reps: int = 0,
    max_minutes: float = 0.0,
    preview: bool = True,
    aura: bool = False,
    bell_reps: int = 5,
):
    global excel_logger
    rep_logger = None

    avatar_enabled = bool(avatar_enabled)

    # One switch decides the three feedback channels, so a condition cannot be
    # half-applied by a mistyped flag with a participant already warmed up.
    if condition is not None:
        fatigue_avatar = (condition == "avatar")
        show_bar = (condition == "bar")
        # The voice belongs to the avatar, so it speaks wherever the avatar is
        # visible and is silent in the bar condition, where there is no body
        # for it to come from. --speak forces it on everywhere.
        speak_prompts = bool(speak) or show_avatar
        # The avatar body is hidden entirely in the bar condition -- the bar
        # is the only feedback there. The renderer keeps running behind it
        # because it owns the rep clock the pacing bell rings off, so the
        # tempo instruction stays identical across conditions.
        show_avatar = (condition != "bar")
        # The aura arrives with the mirroring, so it marks the moment the
        # avatar starts following the participant rather than leading them.
        aura = aura or (condition == "avatar")
        print("=" * 70)
        print("CONDITION: %s" % condition.upper())
        print("  avatar visible                : %s"
              % ("yes, demos %d reps" % demo_reps if show_avatar else "NO"))
        print("  avatar mirrors the participant: %s"
              % ("YES, after the demo" if fatigue_avatar else "no"))
        print("  avatar changes with fatigue   : %s" % ("YES" if fatigue_avatar else "no"))
        print("  health bar                    : %s" % ("YES" if show_bar else "no"))
        print("  spoken fatigue prompts        : %s"
              % ("YES" if speak_prompts else "no"))
        print("  fatigue aura                  : %s"
              % ("YES, once mirroring" if aura else "no"))
        if max_reps or max_minutes:
            print("  stops after                   : %s%s%s"
                  % ("%d reps" % max_reps if max_reps else "",
                     " or " if (max_reps and max_minutes) else "",
                     "%.1f min" % max_minutes if max_minutes else ""))
        print("=" * 70)

    if avatar_squat and exercise != "squat":
        print("=" * 70)
        print("WARNING: the avatar demonstrates SQUATS but --exercise is %r."
              % exercise)
        print("  Squats put no load through the shoulder or elbow, so the")
        print("  fatigue score stays near zero and NO stage prompt will ever")
        print("  fire, however tired the participant gets.")
        print("  Use:  --exercise squat")
        print("=" * 70)

    # start_time is now the TRUE tracking start time (after countdown)
    start_time: float | None = None

    # rgbd_first_time anchors the countdown start
    rgbd_first_time: float | None = None
    countdown_end: float | None = None
    tracking_started = False
    _last_squat_warn = 0.0

    shoulder_tracker: ShoulderTracker | None = None
    elbow_tracker: ElbowTracker | None = None
    trunk_lat_tracker: TrunkTracker | None = None
    trunk_flex_tracker: TrunkFlexTracker | None = None
    squat_tracker: SquatTracker | None = None

    prev_shoulder_fatigue = {"left": False, "right": False}

    # Avatar (picture-in-picture)
    avatar: AvatarRenderer | None = None
    avatar_ready = False
    avatar_last_state: str | None = None
    avatar_init_time: float | None = time.time()  # start avatar timer immediately
    squats_pending = False

    # Fatigue avatar: the body the participant watches, composited straight
    # into the front camera window. Frames are pre-rendered at every 2% of
    # fatigue, so this costs a WebP decode per frame and no 3D work at all.
    fatigue_av = None
    breath = None
    # Created here, not inside the fatigue-avatar branch: every condition must
    # be paced identically, or a difference between them could be the bell
    # rather than the display.
    pacing_bell = None
    if bell_reps > 0 and avatar_enabled:
        try:
            from avatar_fatigue import PacingBell as _PB
            pacing_bell = _PB()
        except Exception as e:
            print("[warn] pacing bell unavailable:", e)
    aura_onset_pct = 100.0 * F_WARN
    aura_full_pct = 100.0 * F_STOP
    _mirroring = False
    _breath_last_phase = 1.0
    _bell_last_phase = 1.0
    _bell_reps_done = 0
    _mirror_last_rep = -1
    _mirror_announced = False
    if fatigue_avatar:
        try:
            from avatar_fatigue import (AURA_COLOR_BGR, BreathSynth,
                                        FatigueAvatar, PacingBell, aura_alpha,
                                        phase_from_depth)
            fatigue_av = FatigueAvatar(root=os.path.dirname(
                os.path.abspath(__file__)))
            # Anchored to the stage thresholds, not to fixed percentages.
            # Breathing arrives with the first warning and is at full volume
            # by the last one; the aura appears at the second warning and is
            # fully lit by the last. Moving F_WARN/F_FAT/F_STOP moves the
            # prompts, the health bar, the breathing and the aura together.
            breath_onset_pct = 100.0 * F_WARN
            breath_full_pct = 100.0 * F_STOP
            # Starts at the first stage -- the point the system first calls
            # them tired -- and is fully lit by the last. F_FAT was tried and
            # is too late: it is the second stage, so the glow only arrived
            # once they were already well into the set.
            aura_onset_pct = 100.0 * F_WARN
            aura_full_pct = 100.0 * F_STOP
            breath = BreathSynth(rep_seconds=fatigue_av.seconds("squat"),
                                 onset_pct=breath_onset_pct,
                                 full_pct=breath_full_pct)
            pass  # bell is created below, for every condition
            print("[fatigue-avatar] %d levels; breathing %s %.0f-%.0f%%; "
                  "bell %s; aura %s"
                  % (len(fatigue_av.levels("squat")),
                     "on" if breath.enabled else "unavailable",
                     breath_onset_pct, breath_full_pct,
                     ("%d reps" % bell_reps)
                     if (pacing_bell and pacing_bell.enabled) else "off",
                     ("%.0f-%.0f%%" % (aura_onset_pct, aura_full_pct))
                     if aura else "off"))
        except Exception as e:
            print("[warn] fatigue avatar unavailable:", e)
            fatigue_av = None
            breath = None

    # ---- FIX: separate smoothers ----
    fatigue_smoother_ui = FatigueSmoother(alpha_up=0.25, alpha_down_active=0.02, alpha_down_rest=0.08)
    fatigue_smoother_avatar = FatigueSmoother(alpha_up=0.35, alpha_down_active=0.02, alpha_down_rest=0.10)

    # ---- Sticky fatigue ----
    F_sticky = 0.0   # fatigue never goes down
    # Rolling window of the smoothed score, used to make the high-water mark
    # require the same evidence the spoken prompts do.
    _F_window: deque = deque()
    # Last time the participant actually completed a rep. Fatigue must not
    # accumulate while they are standing between efforts.
    _last_rep_at: float | None = None
    _rc_prev = 0
    stage_idx = 0    # 0=OK, 1=WARN, 2=FATIGUED, 3=STOP
    _last_rep_count = 0
    _last_rep_time = None
    _stage_cand_since = None
    F_unsticky = 0.0

    # Keep last computed severity (for side display when OAK frame missing)
    joint_severity_last: list[int] | None = None

    # Side camera (webcam) on RIGHT side.
    # On a laptop with a single built-in camera there is usually no second
    # device, so failing to open it is not fatal -- the side view degrades to
    # "not available" and only trunk flexion/extension is lost.
    cap_side = None
    if use_side:
        cap_side = cv2.VideoCapture(side_index)
        if cap_side.isOpened():
            cap_side.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap_side.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap_side.set(cv2.CAP_PROP_FPS, 30)
            cap_side.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            print(f"[warn] no side camera at index {side_index}; "
                  f"continuing without the side view "
                  f"(trunk flexion/extension will not be measured)")
            cap_side.release()
            cap_side = None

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
        # Ankles are required, not optional. Every lower-body measure is built
        # on the shank: knee flexion is the angle between thigh and shank, the
        # trunk-shin angle needs the shin, and valgus is knee separation over
        # ankle separation. Without these two indices `metric_points` has no
        # ankle, `knee_flexion_angle_3d` returns None for both sides, and
        # SquatTracker.update returns before it ever segments a rep -- so the
        # rep count sits at zero for a whole session with nothing raised.
        mp_pose.PoseLandmark.LEFT_ANKLE.value,
        mp_pose.PoseLandmark.RIGHT_ANKLE.value,
    }

    WIN_FRONT = "Front Cam"
    WIN_SIDE = "Side Cam"

    # With --no-preview there are no windows at all. Every imshow and waitKey
    # below goes through _show/_wait so the loop does not have to know.
    if preview:
        cv2.namedWindow(WIN_FRONT, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WIN_SIDE, cv2.WINDOW_NORMAL)

    def _show(win, img):
        if preview:
            cv2.imshow(win, img)

    def _wait():
        # 255 is "no key". waitKey needs a window to pump events, so without
        # one it is skipped entirely and every key test below simply never
        # fires -- ctrl-c is the way out.
        return (cv2.waitKey(1) & 0xFF) if preview else 255

    FRONT_DISPLAY_W, FRONT_DISPLAY_H = 1920, 1080
    # Applied to the side frame the moment it arrives, so every consumer sees
    # an upright person.
    #
    # The reason is geometry, not detection -- MediaPipe finds a sideways body
    # perfectly well (measured: 9/9 frames, visibility 0.98). The problem is
    # that every side-view measure assumes image y is world vertical:
    # `_side_y` reads .y to track hip and shoulder rise, and
    # `trunk_vertical_angle_2d` measures against -y. On an unrotated portrait
    # frame the squat's vertical travel lands on the image X axis, so .y ends
    # up tracking fore-aft sway instead. Measured on a rendered squat, that
    # still returns a healthy-looking coupling r of 0.84 against the correct
    # 0.97 -- a confident number for the wrong quantity, which is worse than
    # no number at all. The aspect correction in `_px` also needs (w, h) the
    # right way round.
    _ROTATE_CODE = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    side_rotate_code = _ROTATE_CODE.get(int(side_rotate))

    # A portrait frame is taller than it is wide, so the preview window has to
    # follow or the participant is squashed into an unreadable strip.
    if int(side_rotate) in (90, 270):
        SIDE_DISPLAY_W, SIDE_DISPLAY_H = 540, 960
    else:
        SIDE_DISPLAY_W, SIDE_DISPLAY_H = 960, 540
    if side_rotate_code is not None:
        print("[side] rotating side camera %d deg clockwise" % int(side_rotate))

    frame_side = None
    results_side = None
    lm_side = None
    side_lower = None
    side_lower_res = None
    trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
    trunk_flex_comp = False

    # UI defaults before tracking starts
    rep_counts = {"left": 0, "right": 0}
    rep_event = {"left": 0, "right": 0}

    with contextlib.ExitStack() as stack:
        front = make_front_source(stack, camera, front_index)
        depth_note = ("depth" if front.has_depth
                      else "no depth -- 3D joints from MediaPipe world landmarks")
        print("[init] front camera: %s (%s)" % (front.label, depth_note))

        intrinsics_K = None
        last_print = 0.0

        try:
            while front.is_running():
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
                        # The opening cue is delivered standing; squats begin
                        # once it finishes, so the avatar is not mid-rep while
                        # telling the participant to get set.
                        #
                        # Deliberately not tied to --exercise: the avatar
                        # demonstrating the movement and which joints the
                        # fatigue score reads are separate concerns.
                        squats_pending = avatar_squat
                        _intro_spoke_at = now
                        _intro_started = False
                    except Exception as e:
                        if (now - last_print) > 2.0:
                            print("[warn] avatar init failed:", e)

                # Start pacing once the opening cue has finished.
                #
                # Two-stage latch: wait for the cue to actually BEGIN, then for
                # it to end. Checking only "not speaking" fires in the gap
                # between speak_async() returning and the clip being set.
                # The timeout is the escape hatch -- if audio never starts at
                # all, the session must not stall waiting for it.
                if squats_pending and avatar is not None:
                    if avatar.is_speaking():
                        _intro_started = True
                    elif _intro_started or (now - _intro_spoke_at) > 5.0:
                        avatar.start_squats()
                        squats_pending = False
                        print("[exercise] squat demo started: %.1f s/rep (%.0f reps/min), "
                          "%s"
                          % (avatar.rep_seconds,
                             60.0 / avatar.rep_seconds if avatar.rep_seconds else 0.0,
                             ("%d demo reps" % demo_reps) if demo_reps > 0
                             else "paced for the whole session"))

                # The avatar demonstrates the tempo, then stands down and lets
                # the participant carry on alone.
                #
                # The baseline is deliberately NOT restarted here. It is built
                # from the participant's own first reps whenever they start
                # squatting, whether or not the avatar was still demonstrating
                # at the time. The trade-off is that the early reps are matched
                # to the avatar's cadence, so the tempo and velocity baselines
                # describe the demonstrated pace rather than a freely chosen
                # one; drift is then measured away from that shared cadence,
                # which is the same reference for every participant.
                if (demo_reps > 0 and avatar is not None
                        and avatar.mode == "squat"
                        and avatar.rep_count >= demo_reps
                        and not avatar.is_speaking()):
                    avatar.stop_squats()
                    print("[exercise] demo over after %d reps -- participant "
                          "self-paced from here; baseline kept from their "
                          "first reps" % avatar.rep_count)

                # 1) SIDE CAM ALWAYS (pose landmarks can run anytime)
                if cap_side is not None:
                    cap_side.grab()
                    ret_s, frame_side = cap_side.retrieve()
                else:
                    ret_s, frame_side = False, None

                if ret_s and frame_side is not None:
                    if side_rotate_code is not None:
                        frame_side = cv2.rotate(frame_side, side_rotate_code)
                    side_rgb = cv2.cvtColor(frame_side, cv2.COLOR_BGR2RGB)
                    results_side = pose_side.process(side_rgb)
                    lm_side = results_side.pose_landmarks.landmark if results_side.pose_landmarks else None

                    if side_lower is not None:
                        side_lower_res = side_lower.update(
                            lm_side, now,
                            frame_wh=(frame_side.shape[1], frame_side.shape[0]),
                        )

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
                    if side_lower is not None:
                        side_lower_res = side_lower.update(None, now)
                    trunk_flex_angle = trunk_flex_base = trunk_flex_delta_mean = trunk_flex_sd_ratio = None
                    trunk_flex_comp = False

                # 2) FRONT FRAME
                rgb_frame, depth = front.read()
                if rgb_frame is None:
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
                        _show(WIN_SIDE, side_show)

                    key = _wait()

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

                FONT = cv2.FONT_HERSHEY_SIMPLEX
                h_f, w_f = rgb_frame.shape[:2]

                # Anchor countdown on FIRST front frame (but do NOT start tracking yet)
                if rgbd_first_time is None:
                    rgbd_first_time = now
                    countdown_end = rgbd_first_time + BASELINE_COUNTDOWN_S
                    print("[init] first front frame received; countdown started")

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
                    rep_txt = "Squat: 0"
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
                    _show(WIN_FRONT, front_show)

                    if frame_side is not None:
                        side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                        _show(WIN_SIDE, side_show)

                    key = _wait()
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
                    squat_tracker = SquatTracker(start_time)
                    # Measures the same sagittal angles as the front
                    # view, from the side camera. Runs in parallel and
                    # is logged, but feeds no score yet -- the point is
                    # to collect the pair on real participants first.
                    side_lower = SideLowerBody()

                    rep_logger = RepLogger(
                        out_dir="logs", condition=condition,
                        participant=participant, start_time_s=start_time)
                    print("[log] per-rep file: %s" % rep_logger.path)

                    excel_logger = ExcelLogger(
                        start_time_s=start_time,
                        cfg=ExcelLoggerConfig(
                            out_dir="logs", flush_every_n_rows=60,
                            file_prefix=("squat_%s" % condition) if condition
                            else "shoulder_metrics"),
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
                    intrinsics_K = front.intrinsics(w, h)

                if now - last_print > 2.0:
                    last_print = now

                # -------------------- Metric points --------------------
                metric_points: dict[int, np.ndarray] = {}
                if lm_front is not None and depth is not None:
                    # OAK path: real depth, Kalman-filtered per joint, then
                    # backprojected through the factory intrinsics.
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
                elif lm_front is not None:
                    # Laptop path: no depth, so take MediaPipe's metric estimate.
                    metric_points = metric_points_from_world_landmarks(
                        results_front, needed_depth_idxs
                    )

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

                # Knee and hip angles come from the SIDE camera when it has
                # them -- it views the sagittal plane face-on, where the front
                # OAK has to dig them out of stereo depth. Falls back to the
                # front camera automatically if the side view drops.
                _sk = side_lower_res["knee_angle"] if side_lower_res else None
                _sh = side_lower_res["hip_angle"] if side_lower_res else None
                squat_res = (squat_tracker.update(metric_points, now,
                                                  lm_side=lm_side,
                                                  side_knee=_sk, side_hip=_sh)
                             if metric_points else None)

                # Every lower-body signal dies together if the front camera
                # cannot see the feet: no ankle point means no knee angle, and
                # no knee angle means a rep is never segmented. That failure is
                # otherwise completely silent -- the rep count just stays at
                # zero for the whole session -- so say it out loud.
                if ((squat_res is None or squat_res["knee_angle"] is None)
                        and now - _last_squat_warn > 5.0):
                    _last_squat_warn = now
                    missing = [nm for nm, i in (
                        ("L ankle", mp_pose.PoseLandmark.LEFT_ANKLE.value),
                        ("R ankle", mp_pose.PoseLandmark.RIGHT_ANKLE.value),
                        ("L knee", mp_pose.PoseLandmark.LEFT_KNEE.value),
                        ("R knee", mp_pose.PoseLandmark.RIGHT_KNEE.value),
                        ("L hip", mp_pose.PoseLandmark.LEFT_HIP.value),
                        ("R hip", mp_pose.PoseLandmark.RIGHT_HIP.value),
                    ) if i not in metric_points]
                    print("[warn] no knee angle -- squat reps are NOT being "
                          "counted. Missing 3D points: %s. Move the front "
                          "camera back until the whole body, feet included, "
                          "stays in view through a full squat."
                          % (", ".join(missing) if missing
                             else "none; points exist but depth is invalid"))

                # The rep count belongs to the tracker, not to any one frame.
                # `squat_res` is None whenever a frame yields no 3D points --
                # someone stepping out of view for a moment, a dropped depth
                # frame -- and reading the count off it made the display fall
                # back to zero, as though the completed reps had been undone.
                # The tracker never forgets them, so ask it instead.
                squat_reps_total = (squat_tracker.rep_count
                                    if squat_tracker is not None else 0)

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

                if squat_res and squat_res["baseline_ready"]:
                    # A squat is one bilateral movement, so the knees and hips
                    # take the movement-level severity instead of each joint
                    # carrying a flag of its own.
                    #
                    # The bands come from the stage thresholds rather than
                    # being fixed at 0.30/0.60. Fixed bands sat entirely above
                    # the thresholds: the health bar emptied and the avatar
                    # announced extreme fatigue at a squat score of 0.20, while
                    # the knees stayed green until 0.30 and never turned red
                    # below 0.60. Two readouts of the same measurement
                    # disagreed because they were on different scales.
                    sc = squat_res["score"]
                    _sev1 = F_WARN / 0.75      # score at the first prompt
                    _sev2 = F_STOP / 0.75      # score at the last prompt
                    sev = 2 if sc >= _sev2 else (1 if sc >= _sev1 else 0)
                    for idx in (LEFT_KNEE_IDX, RIGHT_KNEE_IDX,
                                LEFT_HIP_IDX, RIGHT_HIP_IDX):
                        joint_severity[idx] = max(joint_severity[idx], sev)

                # Same exclusion for the on-screen colouring, or the trunk
                # would be drawn at maximum severity for the whole session.
                trunk_sev = trunk_severity_from_comp(
                    trunk_lat_comp,
                    False if exercise == "squat" else trunk_flex_comp)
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

                # The compensation flags latch, so they survive their tracker
                # losing the pose -- at which point delta_mean is None, the
                # magnitude term is 0, and the flag alone still contributes 0.3
                # to the trunk score. That is 75% of the WARN threshold from a
                # boolean with no live measurement behind it. Only let a flag
                # count while there is a magnitude to corroborate it.
                lat_flag_score = (1.0 if (trunk_lat_comp
                                          and trunk_lat_delta_mean is not None)
                                  else 0.0)
                trunk_lat_score = 0.7 * lat_mag_score + 0.3 * lat_flag_score

                flex_mag_score = 0.0
                if (trunk_flex_delta_mean is not None) and (trunk_flex_tracker.angle_delta_deg > 0):
                    flex_mag = abs(trunk_flex_delta_mean) / trunk_flex_tracker.angle_delta_deg
                    flex_mag_score = max(0.0, min(1.0, flex_mag / 2.0))

                flex_flag_score = (1.0 if (trunk_flex_comp
                                           and trunk_flex_delta_mean is not None)
                                   else 0.0)
                trunk_flex_score = 0.7 * flex_mag_score + 0.3 * flex_flag_score

                # WATCHER B (forward trunk lean, side camera) IS DISABLED FOR
                # SQUATS.
                #
                # It learns "normal" from a fixed 7 s window taken while the
                # participant stands still, then flags any departure from it.
                # Squatting IS a departure from standing still: measured, it
                # saturates at 10 deg of forward lean and every squat exceeds
                # that, so it sat pinned at 1.0 from the first rep and, at 25%
                # of the blend, held the fatigue score at exactly the STOP
                # threshold before the squat signals had a baseline at all.
                #
                # Nothing is lost. Forward lean is already scored inside
                # SquatTracker as `lean` (hip angle read at the same point of
                # every descent) and `coupling` (hips vs chest timing) -- both
                # rep-synchronised, so they compare like with like.
                #
                # Watcher A (lateral lean, front camera) stays: it zeroes the
                # forward/back axis, so 45 deg of forward lean reports 0.00 deg.
                # Shoulder press keeps both, so earlier runs stay comparable.
                if exercise == "squat":
                    trunk_score = trunk_lat_score
                else:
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

                if exercise == "squat":
                    # Squats put no meaningful load through the shoulder or
                    # elbow, so scoring them off the upper limb leaves F pinned
                    # near zero and no fatigue prompt ever fires.
                    #
                    # SquatTracker already combines depth, ascent velocity,
                    # forward lean and knee valgus into one movement-level
                    # score, so there is nothing to re-weight here. Trunk keeps
                    # its own term: it is measured from the side camera and is
                    # independent of everything the squat tracker sees.
                    lower_limb_score = squat_res["score"] if squat_res else 0.0
                    raw_F = _clip01(0.75 * lower_limb_score + 0.25 * trunk_score)
                else:
                    raw_F = _clip01(0.65 * upper_limb_score + 0.35 * trunk_score)

                resting = is_resting_from_vel(ang_velocity, elbow_ang_velocity, vel_thresh_deg_s=15.0)
                # Smoothed but NOT sticky. This is the honest instantaneous
                # reading, and it is what stage decisions and the analysis
                # column are based on.
                _ui = fatigue_smoother_ui.update(raw_F, is_resting=resting)
                # Logged as the honest reading: no stickiness and no asymmetric
                # smoothing, so it can fall as well as rise. This is the column
                # to analyse; final_fatigue_score can only ever go up.
                F_unsticky = float(raw_F)
                F_avatar = fatigue_smoother_avatar.update(raw_F, is_resting=resting)
                # Every score in this file is a FRACTION, 0..1. The avatar, the
                # breathing and the aura all take PERCENT, 0..100, because the
                # baked grid is indexed by percent. Converting once here, with
                # the units in the name, is what stops the two being mixed up --
                # passing 0.45 where 45 was meant snapped the avatar to level 0
                # and silently held it at the fresh posture for a whole session.
                F_avatar_pct = 100.0 * float(F_avatar)

                # -------------------- STICKY: health never goes up --------------------
                #
                # The high-water mark records the highest level the score has
                # been HELD at, not the highest instant it has touched.
                #
                # Taking a plain max meant one bad frame emptied the health bar
                # for the rest of the session while no stage advanced -- the
                # bar needed a single frame, the prompts needed the level
                # sustained across several reps. The two disagreed by design,
                # and the bar was the one telling the participant something
                # that had never really happened.
                #
                # The minimum over a STAGE_HOLD_S window is exactly "the level
                # that was held for the whole window": min >= X if and only if
                # every sample in it was >= X.
                # Only accumulate while they are working.
                #
                # Standing still registers as trunk fatigue -- postural sway is
                # movement, and the trunk term cannot tell it from effort. With
                # a running maximum that meant a participant who finished their
                # set and stood there watching the screen drained the health
                # bar to empty in twenty seconds, having stopped exercising.
                # The squat score was frozen the whole time; only the trunk
                # term moved.
                _rc_now = int(squat_res["rep_count"]) if squat_res else 0
                if _rc_now > _rc_prev:
                    _rc_prev = _rc_now
                    _last_rep_at = now
                _rep_gap = (squat_res.get("rep_seconds") if squat_res else None) or 3.0
                _exercising = (_last_rep_at is not None
                               and (now - _last_rep_at) <= REP_IDLE_REPS * _rep_gap)

                if not _exercising:
                    # Drop the window too, so the first moments after a rest do
                    # not promote a level that was only held while idle.
                    _F_window.clear()

                _F_window.append((now, float(F_avatar)))
                while _F_window and (now - _F_window[0][0]) > STAGE_HOLD_S:
                    _F_window.popleft()
                if (_exercising and _F_window
                        and (now - _F_window[0][0]) >= STAGE_HOLD_S * 0.9):
                    F_sticky = max(F_sticky, min(v for _, v in _F_window))
                F = F_sticky

                # Decided on raw_F, not on any smoothed value. The UI smoother
                # rises at alpha 0.25 and falls at 0.02, so it is asymmetric and
                # biases upward -- the same rectification the per-signal floor
                # had. STAGE_HOLD_S supplies the time filtering instead, without
                # the bias.
                cand = 0
                if raw_F >= F_STOP:
                    cand = 3
                elif raw_F >= F_FAT:
                    cand = 2
                elif raw_F >= F_WARN:
                    cand = 1

                # How long the score has CONTINUOUSLY justified being above the
                # current stage. This resets only when it falls back, never when
                # it climbs further -- resetting on every change meant a score
                # racing past two thresholds kept restarting its own clock, so
                # only the level it happened to settle on ever fired.
                if cand > stage_idx:
                    if _stage_cand_since is None:
                        _stage_cand_since = now
                else:
                    _stage_cand_since = None
                held_s = (now - _stage_cand_since
                          if _stage_cand_since is not None else 0.0)

                # A score built on half the signals is not the same measurement
                # as one built on all of them, so a camera dropping out must
                # not be able to advance a stage on its own.
                confident = bool(squat_res and squat_res.get("score_confident")) \
                    if exercise == "squat" else True

                step_s = STAGE_STEP_S
                if avatar is not None and getattr(avatar, "rep_seconds", 0.0) > 0.0:
                    step_s = max(step_s,
                                 STAGE_STEP_REPS * float(avatar.rep_seconds))
                need_s = STAGE_HOLD_S if stage_idx == 0 else step_s

                # Never talk over the previous cue. The codebase already guards
                # its other speech this way; this block did not, which is what
                # let three prompts overlap into one.
                busy = (avatar is not None and avatar_ready
                        and avatar.is_speaking())

                # Has ANY rep finished recently enough to count as exercising?
                # Not gated on exercise mode: the trunk term alone can cross a
                # threshold from postural sway, so a participant standing still
                # must never be escalated whichever scoring path is in use.
                _reps_now = ((squat_res["rep_count"] if squat_res else 0)
                             + rep_counts["left"] + rep_counts["right"])
                if _reps_now > _last_rep_count:
                    _last_rep_count = _reps_now
                    _last_rep_time = now
                _rep_s = (squat_res.get("rep_seconds") if squat_res else None) or 2.0
                idle = (_last_rep_time is None
                        or (now - _last_rep_time) > REP_IDLE_REPS * _rep_s)

                new_stage = stage_idx
                if (cand > stage_idx and held_s >= need_s
                        and confident and not busy and not idle):
                    new_stage = stage_idx + 1      # one step, never a jump

                if new_stage > stage_idx:
                    # The stage still advances and is still logged when the
                    # prompts are silenced -- only the voice is withheld, so
                    # every condition produces the same analysable columns.
                    if (speak_prompts and avatar_enabled and avatar_ready
                            and avatar is not None):
                        if new_stage == 1:
                            avatar.speak_async("Fatigue increasing. Try to maintain balance.")
                        elif new_stage == 2:
                            avatar.speak_async("High fatigue detected.")
                        elif new_stage == 3:
                            avatar.speak_async("Extreme fatigue detected.")
                    stage_idx = new_stage
                    # The next step has to earn its own hold.
                    _stage_cand_since = now

                # Health bar only when avatar enabled
                if avatar_enabled and show_bar:
                    draw_health_bar(rgb_frame, F_bar=F,
                                    x=10, y=55, w=360, h=18, label="Health")
                    # The numbers the bar, the prompts and the joint colours
                    # are all derived from. Without these on screen, a score
                    # that never leaves its first fifth is indistinguishable
                    # from a participant who is not tiring.
                    _sc = squat_res.get("score") if squat_res else None
                    _br = bool(squat_res.get("baseline_ready")) if squat_res else False
                    _dbg = ("squat %s  raw %.3f  live %.3f  peak %.3f  stage %d  %s"
                            % ("--" if _sc is None else "%.3f" % _sc,
                               float(raw_F), float(F_avatar), float(F_sticky),
                               stage_idx,
                               "baseline ready" if _br else "NO BASELINE"))
                    for _c, _t in (((0, 0, 0), 2), ((235, 235, 235), 1)):
                        cv2.putText(rgb_frame, _dbg, (10, 88),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _c, _t,
                                    cv2.LINE_AA)

                if True:      # always show progress; limits are optional
                    _rc = int(squat_res["rep_count"]) if squat_res else 0
                    _el = (now - start_time) if start_time else 0.0
                    _prog = "reps %d%s   time %d:%02d%s" % (
                        _rc, "/%d" % max_reps if max_reps else "",
                        int(_el // 60), int(_el % 60),
                        "/%d:%02d" % (int(max_minutes), int(max_minutes % 1 * 60))
                        if max_minutes else "")
                    for _c, _t in (((0, 0, 0), 3), ((90, 255, 255), 2)):
                        cv2.putText(rgb_frame, _prog, (10, 122),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, _c, _t,
                                    cv2.LINE_AA)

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
                    _speaking = avatar.is_speaking()

                    # Pacing bell, in every condition. It counts its own reps
                    # rather than stopping when the avatar does: with the
                    # avatar demonstrating for a whole session it would
                    # otherwise ring throughout, still pacing the participant
                    # long after it was meant to have handed the tempo over.
                    if (pacing_bell is not None and _bell_reps_done < bell_reps
                            and avatar.mode == "squat" and not _speaking):
                        _bp = avatar.rep_phase
                        if _bp < _bell_last_phase:
                            pacing_bell.top()
                            _bell_reps_done += 1
                            if _bell_reps_done >= bell_reps:
                                print("[exercise] pacing bell done after "
                                      "%d reps" % bell_reps)
                        elif _bell_last_phase < 0.5 <= _bp:
                            pacing_bell.bottom()
                        _bell_last_phase = _bp
                    if not show_avatar:
                        avatar_frame = None
                    elif fatigue_av is not None and not _speaking:
                        # Two regimes.
                        #
                        # LEADING, during the demonstration reps: the avatar
                        # runs on its own fixed clock and a bell marks the top
                        # and bottom of each rep, so the participant can lock
                        # onto the tempo by ear as well as by eye.
                        #
                        # FOLLOWING, once the demonstration ends: the frame is
                        # chosen from the participant's own squat depth. The
                        # avatar is then at the same point in the movement they
                        # are, so slowing down, pausing at the bottom and
                        # longer gaps between reps all appear on the avatar
                        # without being modelled -- they are not simulated, they
                        # are copied.
                        _pacing = (avatar.mode == "squat")
                        _mirroring = False
                        _state = "squat"
                        if _pacing:
                            _phase = avatar.rep_phase
                        elif squat_res and squat_res.get("norm_depth") is not None:
                            _mirroring = True
                            _phase = phase_from_depth(
                                squat_res["norm_depth"],
                                squat_res.get("phase") != "ascent")
                            if not _mirror_announced:
                                _mirror_announced = True
                                print("[exercise] avatar now mirrors the "
                                      "participant's own tempo and depth")
                        else:
                            _state = "idle"
                            _phase = (now / fatigue_av.seconds("idle")) % 1.0

                        avatar_frame = fatigue_av.frame(
                            fatigue_pct=F_avatar_pct,
                            phase=float(_phase),
                            state=_state)

                        # One breath per rep. While leading, the avatar's own
                        # phase wrap marks the rep. While following, the
                        # participant's rep counter does -- their phase can
                        # hover around the top between reps, which would
                        # retrigger a wrap test over and over.
                        if breath is not None:
                            if _pacing:
                                if _phase < _breath_last_phase:
                                    breath.play_rep(F_avatar_pct)
                                _breath_last_phase = _phase
                            elif squat_res:
                                # Strictly greater, not merely different:
                                # the counter only ever climbs, and if it were
                                # ever reset mid-set an inequality test would
                                # fire a breath on the way back down.
                                _rc = int(squat_res.get("rep_count", 0))
                                if _rc > _mirror_last_rep:
                                    if _mirror_last_rep >= 0:
                                        breath.play_rep(F_avatar_pct)
                                    _mirror_last_rep = _rc
                                elif _rc < _mirror_last_rep:
                                    _mirror_last_rep = _rc
                    else:
                        # Speaking, or no grid: the baked clips are the only
                        # frames that carry lip-sync, so they win here. The
                        # cost is a few seconds at the fresh posture, which
                        # beats a mouth that never moves.
                        avatar_frame = avatar.get_frame()
                        if _speaking and breath is not None:
                            breath.stop()
                        # Keep the phase tracker current, or the wrap test
                        # fires a stray breath the instant speech ends.
                        if avatar.mode == "squat":
                            _breath_last_phase = avatar.rep_phase
                    if avatar_frame is not None:
                        h0, w0 = rgb_frame.shape[:2]
                        src_h, src_w = avatar_frame.shape[:2]
                        PAD = 10

                        # The baked avatar is a full-body 9:16 render, so the
                        # overlay has to keep its aspect ratio -- the old fixed
                        # 120x120 box would squash it. Height tracks the frame
                        # so it stays legible at any capture resolution, capped
                        # at the baked size so it is never upscaled. Raising
                        # AVATAR_SCALE past what the pack holds costs sharpness,
                        # not size -- raise PACK_SCALE in avatar_bake/common.py
                        # and repack to match.
                        AVATAR_H = min(src_h, max(120, int(h0 * AVATAR_SCALE)))
                        AVATAR_W = max(1, int(round(AVATAR_H * src_w / src_h)))

                        avatar_small = cv2.resize(
                            avatar_frame, (AVATAR_W, AVATAR_H), interpolation=cv2.INTER_AREA
                        )

                        x0 = max(0, w0 - AVATAR_W - PAD)
                        y0 = max(0, h0 - AVATAR_H - PAD)
                        AVATAR_W = min(AVATAR_W, w0 - x0)
                        AVATAR_H = min(AVATAR_H, h0 - y0)
                        avatar_small = avatar_small[:AVATAR_H, :AVATAR_W]

                        roi = rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W]

                        if avatar_small.shape[2] == 4:
                            alpha = avatar_small[:, :, 3].astype(np.float32) / 255.0
                            alpha = alpha[..., None]

                            fg = avatar_small[:, :, :3].astype(np.float32)
                            bg = roi.astype(np.float32)

                            # Glow goes under the body, so the halo surrounds
                            # the silhouette instead of washing over it.
                            # Gated on _mirroring, not merely on the condition:
                            # during the demonstration reps the avatar is
                            # leading, not reflecting the participant, and a
                            # glow there would be reporting their fatigue from
                            # a body that is not yet following them.
                            if aura and _mirroring and fatigue_av is not None:
                                _g = aura_alpha(avatar_small, F_avatar_pct,
                                                onset_pct=aura_onset_pct,
                                                full_pct=aura_full_pct)
                                if _g is not None:
                                    _g = _g[..., None]
                                    bg = (bg * (1.0 - _g)
                                          + np.array(AURA_COLOR_BGR, np.float32) * _g)

                            blended = fg * alpha + bg * (1.0 - alpha)
                            rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W] = blended.astype(np.uint8)
                        else:
                            rgb_frame[y0:y0 + AVATAR_H, x0:x0 + AVATAR_W] = avatar_small

                # -------------------- Pace guide --------------------
                # The participant follows the avatar, so the avatar's rep and
                # phase have to be readable at a glance, and the gap between
                # its count and theirs is the pace-adherence signal.
                if (avatar is not None and avatar_ready
                        and avatar.mode == "squat"):
                    avatar_reps = avatar.rep_count
                    going_down = avatar.going_down
                    phase_col = (0, 200, 255) if going_down else (0, 255, 160)

                    # Progress through the current rep. The descent/ascent is
                    # already legible from the avatar itself and from the bar's
                    # colour, so no word for it is drawn.
                    bar_w, bar_h, bx, by = 300, 12, 12, 145
                    cv2.rectangle(rgb_frame, (bx, by), (bx + bar_w, by + bar_h),
                                  (30, 30, 30), -1)
                    cv2.rectangle(rgb_frame, (bx, by),
                                  (bx + int(bar_w * avatar.rep_phase), by + bar_h),
                                  phase_col, -1)
                    cv2.rectangle(rgb_frame, (bx, by), (bx + bar_w, by + bar_h),
                                  (0, 0, 0), 2)

                    user_reps = squat_reps_total
                    pace_txt = f"Rep {avatar_reps}  |  you {user_reps}"
                    cv2.putText(rgb_frame, pace_txt, (12, 190),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(rgb_frame, pace_txt, (12, 190),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

                # -------------------- Rep count text --------------------
                rep_txt = f"Squat: {squat_reps_total}"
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
                _show(WIN_FRONT, front_show)

                if frame_side is not None:
                    side_show = cv2.resize(frame_side, (SIDE_DISPLAY_W, SIDE_DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                    _show(WIN_SIDE, side_show)

                key = _wait()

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

                # -------------------- Session limits --------------------
                # Checked after logging is set up and after the frame is drawn,
                # so the final rep is recorded before the loop ends. The limit
                # is on the PARTICIPANT's reps, not the avatar's -- the avatar
                # keeps its own count and would stop the session early while
                # demonstrating.
                if (max_reps or max_minutes) and start_time is not None:
                    _done_reps = int(squat_res["rep_count"]) if squat_res else 0
                    _elapsed = now - start_time
                    _hit = None
                    if max_reps and _done_reps >= max_reps:
                        _hit = "%d reps" % _done_reps
                    elif max_minutes and _elapsed >= max_minutes * 60.0:
                        _hit = "%.1f minutes" % (_elapsed / 60.0)
                    if _hit:
                        print("[session] limit reached (%s) -- stopping" % _hit)
                        break

                # -------------------- Per-rep logging --------------------
                # Placed after the score, the stage and the drawing, so the row
                # holds the values as they stood when the rep closed.
                if rep_logger is not None:
                    if rep_logger.maybe_log(squat_res, now,
                                            float(F_unsticky), float(F_sticky),
                                            int(stage_idx)):
                        print("[rep] %d logged" % squat_res["rep_count"])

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
                        fatigue_score_unsticky=F_unsticky,
                        squat_weight_available=(squat_res["weight_available"]
                                                if squat_res else None),
                        squat_score_confident=(squat_res["score_confident"]
                                               if squat_res else None),
                        squat_angle_source=(squat_res["angle_source"]
                                            if squat_res else None),

                        squat_rep_count=squat_reps_total,
                        squat_depth_loss_pct=(squat_res["depth_loss_pct"]
                                              if squat_res else None),
                        squat_vel_loss_pct=(squat_res["vel_loss_pct"]
                                            if squat_res else None),
                        squat_rep_seconds=(squat_res["rep_seconds"]
                                           if squat_res else None),
                        squat_tempo_gain_pct=(squat_res["tempo_gain_pct"]
                                              if squat_res else None),
                        squat_coupling_r=(squat_res["coupling_r"]
                                          if squat_res else None),
                        squat_coupling_drop=(squat_res["coupling_drop"]
                                             if squat_res else None),
                        squat_lean_loss_pct=(squat_res["lean_gain_pct"]
                                             if squat_res else None),
                        squat_valgus_loss_pct=(squat_res["valgus_loss_pct"]
                                               if squat_res else None),
                        squat_asymmetry_deg=(squat_res["asymmetry_deg"]
                                             if squat_res else None),
                        squat_score=(squat_res["score"] if squat_res else None),
                        front_knee_angle_deg=(squat_res["knee_angle"]
                                              if squat_res else None),
                        front_hip_angle_deg=(squat_res["hip_angle"]
                                             if squat_res else None),
                        side_knee_angle_deg=(side_lower_res["knee_angle"]
                                             if side_lower_res else None),
                        side_knee_vel_deg_s=(side_lower_res["knee_vel_deg_s"]
                                             if side_lower_res else None),
                        side_hip_angle_deg=(side_lower_res["hip_angle"]
                                            if side_lower_res else None),
                        side_trunk_vertical_deg=(
                            side_lower_res["trunk_vertical_deg"]
                            if side_lower_res else None),
                        side_near_leg=(side_lower_res["near_side"]
                                       if side_lower_res else None),
                        avatar_rep_count=(
                            avatar.rep_count
                            if (avatar is not None and avatar_ready
                                and avatar.mode == "squat") else None),
                        avatar_rep_phase=(
                            avatar.rep_phase
                            if (avatar is not None and avatar_ready
                                and avatar.mode == "squat") else None),
                    )

        finally:
            pose_front.close()
            pose_side.close()
            if cap_side is not None:
                cap_side.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    main(
        avatar_enabled=(not args.no_avatar),
        camera=args.camera,
        front_index=args.front_index,
        side_index=args.side_index,
        side_rotate=args.side_rotate,
        use_side=(not args.no_side),
        exercise=args.exercise,
        avatar_squat=(not args.no_squat),
        demo_reps=args.demo_reps,
        fatigue_avatar=args.fatigue_avatar,
        condition=args.condition,
        participant=args.participant,
        speak=args.speak,
        max_reps=args.max_reps,
        max_minutes=args.max_minutes,
        preview=(not args.no_preview),
        aura=args.aura,
        bell_reps=args.bell_reps,
    )
