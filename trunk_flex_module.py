# trunk_flex_module.py

import time
import numpy as np  # type: ignore
from collections import deque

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


def trunk_flex_angle_vs_vertical(lm_side):
    
    if lm_side is None:
        return None

    RIGHT_SHOULDER = 12
    RIGHT_HIP = 24

    sh = to_np(lm_side[RIGHT_SHOULDER])
    hip = to_np(lm_side[RIGHT_HIP])

    trunk_vec = sh - hip

    # project into image XY plane (ignore Z, which is not true depth)
    trunk_xy = np.array([trunk_vec[0], trunk_vec[1], 0], dtype=np.float32)

    if np.linalg.norm(trunk_xy) < 1e-6:
        return None

    # vertical axis in camera image (up = -y)
    vertical = np.array([0, -1, 0], dtype=np.float32)

    return angle_between(trunk_xy, vertical, deg=True)


class TrunkFlexTracker:
    

    def __init__(
        self,
        start_time: float,
        baseline_duration: float = 7.0,
        start_delay: float = 5.0,
        window_size: int = 45,
        angle_delta_deg: float = 1.0,    # initial; overridden after baseline
        sd_ratio_thresh: float = 1.2,    # how much SD must increase vs baseline
        hold_windows: int = 3,
        exit_factor: float = 0.5,
    ):
        self.start_time = start_time
        self.baseline_duration = baseline_duration
        self.start_delay = start_delay

        # baseline storage
        self._baseline_samples = []
        self.baseline_mean = None
        self.baseline_sd = None
        self.baseline_done = False

        # sliding window
        self.window_size = window_size
        self.angle_window = deque(maxlen=window_size)

        # thresholds & state
        self.angle_delta_deg = angle_delta_deg
        self.sd_ratio_thresh = sd_ratio_thresh
        self.hold_windows = hold_windows
        self.exit_factor = exit_factor

        self._recent_flags = deque(maxlen=hold_windows)
        self._latched = False

        # auto threshold hyperparam
        self.K_ANGLE = 1.75  # SD multiplier for angle threshold

        # ---------- Part 3: jitter guard ----------
        # If angle changes by less than this (deg), snap to last value (post-baseline)
        self.JITTER_DEADBAND_DEG = 0.25

    def _compute_baseline_stats(self):
        """Compute baseline mean/SD and auto-set angle_delta_deg."""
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
            f"[TrunkFlex] Baseline mean={self.baseline_mean:.2f}, "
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

    def update(self, lm_side):
        now = time.time()
        elapsed = now - self.start_time
        flex_elapsed = elapsed - self.start_delay

        trunk_flex_angle = None
        trunk_flex_comp = self._latched
        delta_mean = None
        sd_ratio = None

        if flex_elapsed < 0:
            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        if lm_side is None:
            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        trunk_flex_angle = trunk_flex_angle_vs_vertical(lm_side)
        if trunk_flex_angle is None:
            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        # ---------- baseline ----------
        if not self.baseline_done:
            if flex_elapsed < self.baseline_duration:
                self._baseline_samples.append(trunk_flex_angle)
            else:
                self._compute_baseline_stats()
                self.baseline_done = True

            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        # ---------- post-baseline ----------
        if self.baseline_mean is None or self.baseline_sd is None:
            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        # ---------- Part 3: jitter guard ----------
        if len(self.angle_window) > 0:
            last = self.angle_window[-1]
            if abs(trunk_flex_angle - last) < self.JITTER_DEADBAND_DEG:
                trunk_flex_angle = last

        self.angle_window.append(trunk_flex_angle)

        if len(self.angle_window) < self.window_size:
            return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)

        window_arr = np.array(self.angle_window, dtype=np.float32)
        window_mean = float(np.mean(window_arr))
        window_sd = float(np.std(window_arr))

        delta_mean = window_mean - self.baseline_mean
        sd_ratio = window_sd / self.baseline_sd if self.baseline_sd > 0 else 1.0

        trunk_flex_comp = self._update_fatigue_flag(delta_mean, sd_ratio)

        return (trunk_flex_angle, self.baseline_mean, trunk_flex_comp, delta_mean, sd_ratio)
