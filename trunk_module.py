# trunk_module.py  (FRONT VIEW: LATERAL TRUNK SWAY)
import time
import numpy as np  # type: ignore
from collections import deque
from mediapipe import solutions as mp_solutions  # type: ignore

mp_pose = mp_solutions.pose


# ---------- small helpers ----------
def to_np(lm):
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros_like(v)


def angle_between(a, b, deg=True):
    a_u = unit(a)
    b_u = unit(b)
    dot = np.clip(np.dot(a_u, b_u), -1.0, 1.0)
    ang = np.arccos(dot)
    return np.degrees(ang) if deg else ang


def _midpoint_from_metric(metric_points: dict[int, np.ndarray], idx_a: int, idx_b: int) -> np.ndarray | None:
    """Return midpoint (meters) if both points exist."""
    if idx_a not in metric_points or idx_b not in metric_points:
        return None
    return 0.5 * (metric_points[idx_a] + metric_points[idx_b])


def trunk_angle_vs_vertical(lm_front, metric_points: dict[int, np.ndarray] | None = None):
    """
    Lateral trunk lean angle vs vertical using mid-shoulder and mid-hip.

    If `metric_points` exists (OAK metric XYZ in meters), we compute the angle in
    *metric X–Y plane* (Z=0) for cross-session / cross-distance consistency.

    Fallback: MediaPipe XY plane (unitless) if metric_points missing.
    """
    if lm_front is None:
        return None

    # Indices
    L_SH = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    R_SH = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    L_HIP = mp_pose.PoseLandmark.LEFT_HIP.value
    R_HIP = mp_pose.PoseLandmark.RIGHT_HIP.value

    # ---- Preferred path: metric_points (meters) ----
    if metric_points is not None:
        sh_mid = _midpoint_from_metric(metric_points, L_SH, R_SH)
        hip_mid = _midpoint_from_metric(metric_points, L_HIP, R_HIP)

        # Need all 4 joints present
        if sh_mid is not None and hip_mid is not None:
            trunk_vec = sh_mid - hip_mid

            # LATERAL lean in front view => use metric X–Y plane only
            trunk_xy = np.array([trunk_vec[0], trunk_vec[1], 0.0], dtype=np.float32)
            if np.linalg.norm(trunk_xy) < 1e-6:
                return None

            # camera image Y grows downward, so "up" is -Y
            vertical = np.array([0.0, -1.0, 0.0], dtype=np.float32)
            return angle_between(trunk_xy, vertical, deg=True)

    # ---- Fallback: MediaPipe (unitless XY) ----
    sh_mid = 0.5 * (to_np(lm_front[L_SH]) + to_np(lm_front[R_SH]))
    hip_mid = 0.5 * (to_np(lm_front[L_HIP]) + to_np(lm_front[R_HIP]))

    trunk_vec = sh_mid - hip_mid
    trunk_xy = np.array([trunk_vec[0], trunk_vec[1], 0.0], dtype=np.float32)

    if np.linalg.norm(trunk_xy) < 1e-6:
        return None

    vertical = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    return angle_between(trunk_xy, vertical, deg=True)


class TrunkTracker:
    """
    Tracks LATERAL trunk lean based on FRONT-VIEW landmarks.
    Now supports metric_points for metric-consistent lateral sway.
    """

    def __init__(
        self,
        start_time: float,
        baseline_duration: float = 7.0,
        start_delay: float = 5.0,
        window_size: int = 45,
        angle_delta_deg: float = 1.0,
        sd_ratio_thresh: float = 1.2,
        hold_windows: int = 3,
        exit_factor: float = 0.5,
    ):
        self.start_time = start_time
        self.baseline_duration = baseline_duration
        self.start_delay = start_delay

        self._baseline_samples = []
        self.baseline_mean = None
        self.baseline_sd = None
        self.baseline_done = False

        self.window_size = window_size
        self.angle_window = deque(maxlen=window_size)

        self.angle_delta_deg = angle_delta_deg
        self.sd_ratio_thresh = sd_ratio_thresh
        self.hold_windows = hold_windows
        self.exit_factor = exit_factor

        self._recent_flags = deque(maxlen=hold_windows)
        self._latched = False

        self.K_ANGLE = 1.75

    def _compute_baseline_stats(self):
        if not self._baseline_samples:
            return

        arr = np.array(self._baseline_samples, dtype=np.float32)
        self.baseline_mean = float(np.mean(arr))
        sd = float(np.std(arr))
        self.baseline_sd = sd if sd > 1e-6 else 1e-6

        raw_angle_delta = self.K_ANGLE * self.baseline_sd
        # Floor raised from 1.0 to 3.0 deg. The floor is a guard for when the
        # 7 s baseline window happens to catch an unusually still stretch and
        # under-reports the person's real variation. At 1.0 deg it sat BELOW
        # ordinary postural sway: standing still and shifting weight by 1.5 deg
        # drove the trunk score to 0.71 and the blended fatigue score to 0.25,
        # firing a fatigue prompt at someone who was not exercising at all.
        self.angle_delta_deg = float(np.clip(raw_angle_delta, 3.0, 6.0))

        print(
            f"[Trunk] Baseline mean={self.baseline_mean:.2f}, "
            f"sd={self.baseline_sd:.2f}, "
            f"angle_delta_deg(auto)={self.angle_delta_deg:.2f}"
        )

    def _update_fatigue_flag(self, delta_mean, sd_ratio) -> bool:
        mean_lean_flag = abs(delta_mean) >= self.angle_delta_deg
        var_flag = sd_ratio >= self.sd_ratio_thresh

        enter_now = mean_lean_flag and var_flag
        self._recent_flags.append(enter_now)

        if len(self._recent_flags) < self.hold_windows:
            return self._latched

        if not self._latched and all(self._recent_flags):
            self._latched = True

        if self._latched and abs(delta_mean) < self.exit_factor * self.angle_delta_deg:
            self._latched = False

        return self._latched

    def update(self, lm_front, metric_points: dict[int, np.ndarray] | None = None):
        """
        Returns:
            trunk_lat_angle : deg
            baseline_mean   : deg
            trunk_lat_comp  : bool
            delta_mean      : deg
            sd_ratio        : unitless
        """
        now = time.time()
        elapsed = now - self.start_time
        trunk_elapsed = elapsed - self.start_delay

        trunk_lat_angle = None
        trunk_lat_comp = self._latched
        delta_mean = None
        sd_ratio = None

        if trunk_elapsed < 0:
            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        if lm_front is None:
            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        trunk_lat_angle = trunk_angle_vs_vertical(lm_front, metric_points=metric_points)
        if trunk_lat_angle is None:
            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        # ---------- baseline collection ----------
        if not self.baseline_done:
            if trunk_elapsed < self.baseline_duration:
                self._baseline_samples.append(trunk_lat_angle)
            else:
                self._compute_baseline_stats()
                self.baseline_done = True

            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        # ---------- post-baseline ----------
        if self.baseline_mean is None or self.baseline_sd is None:
            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        self.angle_window.append(trunk_lat_angle)

        if len(self.angle_window) < self.window_size:
            return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)

        window_arr = np.array(self.angle_window, dtype=np.float32)
        window_mean = float(np.mean(window_arr))
        window_sd = float(np.std(window_arr))

        delta_mean = window_mean - self.baseline_mean
        sd_ratio = window_sd / self.baseline_sd if self.baseline_sd > 0 else 1.0

        trunk_lat_comp = self._update_fatigue_flag(delta_mean, sd_ratio)

        return (trunk_lat_angle, self.baseline_mean, trunk_lat_comp, delta_mean, sd_ratio)
