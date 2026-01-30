# elbow_module.py (2D FRONT VIEW) — UPDATED (no lockout required)

import time
import numpy as np  # type: ignore
from mediapipe import solutions as mp_solutions  # type: ignore

mp_pose = mp_solutions.pose


# ---------- small helpers ----------
def unit2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v * 0.0


def angle_between_2d(a: np.ndarray, b: np.ndarray) -> float | None:
    """Angle between 2D vectors a and b in degrees."""
    if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
        return None
    a_u = unit2(a)
    b_u = unit2(b)
    dot = float(np.clip(np.dot(a_u, b_u), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def elbow_flexion_angle_2d_px(lm_front, frame_shape, side="right") -> float | None:
    """
    2D elbow flexion/extension angle in degrees using pixel coords (front view).
    Angle at elbow between vectors:
      elbow->shoulder and elbow->wrist
    Returns:
      ~180 when straight, smaller when flexed.
    """
    if lm_front is None:
        return None

    h, w = frame_shape[:2]

    if side == "right":
        sh_i, el_i, wr_i = 12, 14, 16
    else:
        sh_i, el_i, wr_i = 11, 13, 15

    sh = np.array([lm_front[sh_i].x * w, lm_front[sh_i].y * h], dtype=np.float32)
    el = np.array([lm_front[el_i].x * w, lm_front[el_i].y * h], dtype=np.float32)
    wr = np.array([lm_front[wr_i].x * w, lm_front[wr_i].y * h], dtype=np.float32)

    v1 = sh - el  # elbow -> shoulder
    v2 = wr - el  # elbow -> wrist

    return angle_between_2d(v1, v2)


class ElbowTracker:
    """
    Front-view elbow fatigue tracking (left/right), 2D only.
    Tracks ROM (Range of Motion) and Velocity Loss.

    IMPORTANT CHANGE:
      A rep no longer requires reaching a high "DOWN_TH" (near lockout) to be counted.
      Rep ends at the TOP turning point using angular velocity sign change.
    """

    def __init__(
        self,
        start_time: float,
        sides=("left", "right"),
        # Rep thresholds (deg):
        # We still use UP_TH as "bottom zone" gate, but we DO NOT require full lockout to end.
        up_th=150.0,
        down_th=160.0,  # soft fallback only (lower than before)
        baseline_reps=5,
        window_reps=3,
        drop_pct=0.045,
    ):
        self.start_time = start_time
        self.sides = list(sides)

        self.UP_TH = float(up_th)
        self.DOWN_TH = float(down_th)

        self.BASELINE_REPS = int(baseline_reps)
        self.WINDOW_REPS = int(window_reps)
        self.DROP_PCT = float(drop_pct)
        self.PROG_DROP_PCT = self.DROP_PCT / 2.0

        # per-side ROM trackers
        self.baseline_roms = {s: [] for s in self.sides}
        self.baseline_ready = {s: False for s in self.sides}

        # windowed ROM
        self.window_reps = {s: [] for s in self.sides}
        self.window_means = {s: [] for s in self.sides}
        self.progressive_drop_streak = {s: 0 for s in self.sides}

        # rep state
        # "down" = waiting at/below bottom gate
        # "up"   = in rep (ascending), will finish on peak/reversal
        self.state = {s: "down" for s in self.sides}

        # extrema during rep
        self.rep_min = {s: None for s in self.sides}  # min angle (bottom)
        self.rep_max = {s: None for s in self.sides}  # max angle (top)

        # ---------------- velocity / smoothing ----------------
        self.angle_ema = {s: None for s in self.sides}
        self.prev_angle = {s: None for s in self.sides}
        self.prev_time = {s: start_time for s in self.sides}
        self.ang_vel = {s: None for s in self.sides}

        self.VEL_ALPHA = 0.35  # slightly less lag than 0.4
        self.VEL_WINDOW_SIZE = 30
        self.vel_window = {s: [] for s in self.sides}

        # peak concentric velocity per rep
        self.current_rep_pcv = {s: None for s in self.sides}
        self.pcv_history = {s: [] for s in self.sides}

        # velocity baseline & windows
        self.vel_baseline_pcv = {s: None for s in self.sides}
        self.vel_baseline_ready = {s: False for s in self.sides}
        self.vel_window_reps = {s: [] for s in self.sides}
        self.vel_window_means = {s: [] for s in self.sides}
        self.vel_loss_history = {s: [] for s in self.sides}
        self.vel_loss_current = {s: None for s in self.sides}

        # velocity thresholds (percent loss vs baseline PCV)
        self.VEL_ONSET_PCT = 10.0
        self.VEL_PROGRESS_PCT = 25.0

        # ---------------- NEW: peak detection params ----------------
        self.OMEGA_EPS = 5.0  # deg/s; ignore tiny sign noise
        self.NEG_STREAK_N = 3  # frames of "clearly negative" to confirm reversal
        self.neg_streak = {s: 0 for s in self.sides}

        self.MIN_REP_ROM_DEG = 6.0  # reject tiny reps (noise)
        self.DEBUG = False

    def _fatigue_drop_pct(self, baseline, current):
        if baseline is None or current is None or baseline <= 1e-6:
            return None
        return 100.0 * (baseline - current) / baseline

    def process_front_landmarks(self, lm_front, frame_shape):
        elapsed = time.time() - self.start_time

        elbow_angles = {s: None for s in self.sides}
        fatigue_flag = {s: False for s in self.sides}
        fatigue_progress_flag = {s: False for s in self.sides}
        drop_pct = {s: None for s in self.sides}
        baseline_val = {s: None for s in self.sides}
        current_val = {s: None for s in self.sides}
        baseline_counts = {s: len(self.baseline_roms[s]) for s in self.sides}
        ang_velocity = {s: None for s in self.sides}
        vel_loss = {s: None for s in self.sides}

        if lm_front is None:
            return (
                elbow_angles, baseline_val, current_val, fatigue_flag,
                fatigue_progress_flag, drop_pct, baseline_counts,
                ang_velocity, vel_loss,
            )

        # --- compute elbow angles ---
        for s in self.sides:
            elbow_angles[s] = elbow_flexion_angle_2d_px(lm_front, frame_shape, side=s)

        # --- smooth + angular velocity ---
        now_global = time.time()

        for s in self.sides:
            raw_ang = elbow_angles[s]
            if raw_ang is None:
                continue

            if self.angle_ema[s] is None:
                self.angle_ema[s] = float(raw_ang)
            else:
                self.angle_ema[s] = (
                    self.VEL_ALPHA * float(raw_ang)
                    + (1.0 - self.VEL_ALPHA) * float(self.angle_ema[s])
                )
            sm_ang = float(self.angle_ema[s])

            prev_t = self.prev_time[s]
            dt = now_global - prev_t if prev_t is not None else None

            if dt is not None and dt > 1e-3 and self.prev_angle[s] is not None:
                dtheta = sm_ang - float(self.prev_angle[s])

                if abs(dtheta) < 100.0:
                    omega = dtheta / dt
                    self.ang_vel[s] = omega
                    ang_velocity[s] = omega

                    vw = self.vel_window[s]
                    vw.append(omega)
                    if len(vw) > self.VEL_WINDOW_SIZE:
                        vw.pop(0)

            self.prev_angle[s] = sm_ang
            self.prev_time[s] = now_global

        # ---------------- REP LOGIC ----------------
        rep_rom = {s: None for s in self.sides}

        for s in self.sides:
            ang = self.angle_ema[s]
            if ang is None:
                continue
            ang = float(ang)

            omega = ang_velocity[s]

            # ---- state: DOWN (waiting near bottom) ----
            if self.state[s] == "down":
                self.neg_streak[s] = 0  # reset peak detector

                # Gate: only allow starting a rep when we're sufficiently flexed (bottom-ish)
                # AND we start moving upward (omega positive), so we don't start mid-air.
                if ang < self.UP_TH and omega is not None and omega > self.OMEGA_EPS:
                    self.state[s] = "up"
                    self.rep_min[s] = ang
                    self.rep_max[s] = ang
                    self.current_rep_pcv[s] = None

                    if self.DEBUG:
                        print(f"[ELBOW:{s}] START rep ang={ang:.1f}")

            # ---- state: UP (in rep, ascending) ----
            elif self.state[s] == "up":
                # update extrema
                if self.rep_min[s] is None or ang < float(self.rep_min[s]):
                    self.rep_min[s] = ang
                if self.rep_max[s] is None or ang > float(self.rep_max[s]):
                    self.rep_max[s] = ang

                # PCV (flexion is negative omega; during lowering you’ll see negative)
                if omega is not None and omega < 0.0:
                    speed = abs(float(omega))
                    if self.current_rep_pcv[s] is None or speed > float(self.current_rep_pcv[s]):
                        self.current_rep_pcv[s] = speed

                # Peak detection: rep ends when extension stops and begins to reverse (omega becomes clearly negative)
                if omega is not None and omega < -self.OMEGA_EPS:
                    self.neg_streak[s] += 1
                else:
                    self.neg_streak[s] = 0

                # Condition A (preferred): confirmed reversal
                reversal_done = self.neg_streak[s] >= self.NEG_STREAK_N

                # Condition B (fallback): reached a reasonable top threshold anyway
                threshold_done = ang > self.DOWN_TH

                if reversal_done or threshold_done:
                    # finalize rep
                    self.state[s] = "down"
                    self.neg_streak[s] = 0

                    if self.rep_min[s] is not None and self.rep_max[s] is not None:
                        rom = float(self.rep_max[s] - self.rep_min[s])
                        if rom >= self.MIN_REP_ROM_DEG:
                            rep_rom[s] = rom
                            if self.DEBUG:
                                print(
                                    f"[ELBOW:{s}] END rep ROM={rom:.1f} "
                                    f"(max={float(self.rep_max[s]):.1f}, min={float(self.rep_min[s]):.1f})"
                                )

                    # ---- velocity processing ----
                    if self.current_rep_pcv[s] is not None:
                        self.pcv_history[s].append(float(self.current_rep_pcv[s]))

                        if (not self.vel_baseline_ready[s]) and len(self.pcv_history[s]) >= self.BASELINE_REPS:
                            baseline_pcv = float(np.mean(self.pcv_history[s][: self.BASELINE_REPS]))
                            self.vel_baseline_pcv[s] = baseline_pcv
                            self.vel_baseline_ready[s] = True

                        if self.vel_baseline_ready[s] and elapsed > 5:
                            self.vel_window_reps[s].append(float(self.current_rep_pcv[s]))

                            if len(self.vel_window_reps[s]) >= self.WINDOW_REPS:
                                v_mean = float(np.mean(self.vel_window_reps[s]))
                                self.vel_window_means[s].append(v_mean)
                                self.vel_window_reps[s].clear()

                                v_base = self.vel_baseline_pcv[s]
                                if v_base is not None and v_base > 1e-6:
                                    vloss = 100.0 * (v_base - v_mean) / v_base
                                    self.vel_loss_history[s].append(vloss)
                                    self.vel_loss_current[s] = vloss
                                    vel_loss[s] = vloss

                    # reset rep vars
                    self.rep_min[s] = None
                    self.rep_max[s] = None
                    self.current_rep_pcv[s] = None

        # ---------------- BASELINE & WINDOW (ROM) ----------------
        window_completed = {s: False for s in self.sides}

        for s in self.sides:
            if rep_rom[s] is not None and elapsed > 5:
                if not self.baseline_ready[s]:
                    self.baseline_roms[s].append(float(rep_rom[s]))
                    if len(self.baseline_roms[s]) >= self.BASELINE_REPS:
                        self.baseline_ready[s] = True
                else:
                    self.window_reps[s].append(float(rep_rom[s]))
                    if len(self.window_reps[s]) >= self.WINDOW_REPS:
                        w_mean = float(np.mean(self.window_reps[s]))
                        self.window_means[s].append(w_mean)
                        self.window_reps[s].clear()
                        window_completed[s] = True

        # ---------------- FATIGUE FLAGS ----------------
        rom_fatigue_flag = {s: False for s in self.sides}
        rom_fatigue_progress = {s: False for s in self.sides}

        for s in self.sides:
            if self.baseline_ready[s] and len(self.baseline_roms[s]) > 0:
                baseline_val[s] = float(np.mean(self.baseline_roms[s]))

                if len(self.window_means[s]) > 0:
                    current_val[s] = float(self.window_means[s][-1])

                    # Initial drop
                    if current_val[s] < baseline_val[s] * (1.0 - self.DROP_PCT):
                        rom_fatigue_flag[s] = True

                    # Progressive drop
                    if window_completed[s] and len(self.window_means[s]) >= 2:
                        prev_val = float(self.window_means[s][-2])
                        if current_val[s] < prev_val * (1.0 - self.PROG_DROP_PCT):
                            self.progressive_drop_streak[s] += 1
                        else:
                            self.progressive_drop_streak[s] = 0

                    if rom_fatigue_flag[s] and self.progressive_drop_streak[s] >= 2:
                        rom_fatigue_progress[s] = True

                drop_pct[s] = self._fatigue_drop_pct(baseline_val[s], current_val[s])

        # ---------------- COMBINE FLAGS ----------------
        for s in self.sides:
            vloss = vel_loss[s]
            if vloss is None:
                vloss = self.vel_loss_current[s]
                if vloss is not None:
                    vel_loss[s] = vloss

            vel_onset = vloss is not None and float(vloss) >= self.VEL_ONSET_PCT
            vel_progress = vloss is not None and float(vloss) >= self.VEL_PROGRESS_PCT

            fatigue_flag[s] = rom_fatigue_flag[s] or vel_onset
            fatigue_progress_flag[s] = rom_fatigue_progress[s] or vel_progress

        return (
            elbow_angles,
            baseline_val,
            current_val,
            fatigue_flag,
            fatigue_progress_flag,
            drop_pct,
            baseline_counts,
            ang_velocity,
            vel_loss,
        )