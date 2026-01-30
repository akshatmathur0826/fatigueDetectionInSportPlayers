# shoulder_module.py

import time
import numpy as np  # type: ignore
from mediapipe import solutions as mp_solutions  # type: ignore

mp_pose = mp_solutions.pose


# ---------- small helpers ----------
def to_np(lm):
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v * 0.0


def angle_between(a, b, deg=True):
    a_u = unit(a)
    b_u = unit(b)
    dot = np.clip(np.dot(a_u, b_u), -1.0, 1.0)
    ang = np.arccos(dot)
    return np.degrees(ang) if deg else ang


# ---------- shoulder abduction angle (legacy XY plane) ----------
def shoulder_abduction_angle_xy(landmarks, image_w, image_h, side="right"):
    if side == "right":
        shoulder = landmarks[12]
        elbow = landmarks[14]
    else:  # left
        shoulder = landmarks[11]
        elbow = landmarks[13]

    sh = to_np(shoulder)
    el = to_np(elbow)

    # trunk vector based on mid-shoulder and mid-hip
    sh_mid = 0.5 * (to_np(landmarks[11]) + to_np(landmarks[12]))
    hip_mid = 0.5 * (to_np(landmarks[23]) + to_np(landmarks[24]))
    trunk_vec = sh_mid - hip_mid  # goes upward
    upper_arm_vec = el - sh  # shoulder -> elbow

    # project to XY plane (front view)
    trunk_xy = np.array([trunk_vec[0], trunk_vec[1], 0.0], dtype=np.float32)
    upper_xy = np.array([upper_arm_vec[0], upper_arm_vec[1], 0.0], dtype=np.float32)

    if np.linalg.norm(upper_xy) < 1e-6 or np.linalg.norm(trunk_xy) < 1e-6:
        return None

    return angle_between(upper_xy, trunk_xy, deg=True)


# ---------- shoulder abduction angle (true 3D metric, meters) ----------
def shoulder_abduction_angle_3d(metric_points: dict[int, np.ndarray], side="right"):
    # Mediapipe indices
    if side == "right":
        shoulder_i, elbow_i = 12, 14
    else:
        shoulder_i, elbow_i = 11, 13

    lsh_i, rsh_i = 11, 12
    lhip_i, rhip_i = 23, 24

    need = [shoulder_i, elbow_i, lsh_i, rsh_i, lhip_i, rhip_i]
    for i in need:
        if i not in metric_points or metric_points[i] is None:
            return None

    sh = metric_points[shoulder_i]
    el = metric_points[elbow_i]
    sh_mid = 0.5 * (metric_points[lsh_i] + metric_points[rsh_i])
    hip_mid = 0.5 * (metric_points[lhip_i] + metric_points[rhip_i])

    trunk_vec = sh_mid - hip_mid
    upper_arm_vec = el - sh

    if np.linalg.norm(upper_arm_vec) < 1e-6 or np.linalg.norm(trunk_vec) < 1e-6:
        return None

    return angle_between(upper_arm_vec, trunk_vec, deg=True)


class ShoulderTracker:
    def __init__(
        self,
        start_time: float,
        sides=("left", "right"),
        up_th=40.0,
        down_th=100.0,
        baseline_reps=5,
        window_reps=3,
        drop_pct=0.035,
        posture_hold_time=3.0,
    ):
        self.start_time = start_time
        self.sides = list(sides)

        # thresholds for rep detection
        self.UP_TH = up_th
        self.DOWN_TH = down_th

        # ROM fatigue config
        self.BASELINE_REPS = baseline_reps
        self.WINDOW_REPS = window_reps
        self.DROP_PCT = drop_pct  # fraction drop from baseline for ROM fatigue onset
        self.POSTURE_HOLD_TIME = posture_hold_time  # sec to hold hips/knees posture

        # smaller per-window drop threshold for ROM progression (worsening)
        self.PROG_DROP_PCT = self.DROP_PCT / 2.0

        # per-side ROM trackers
        self.baseline_roms = {s: [] for s in self.sides}
        self.baseline_ready = {s: False for s in self.sides}

        # DISCRETE ROM windows: collect ROMs for current window, then reset
        self.window_reps = {s: [] for s in self.sides}  # current window's rep ROMs
        self.window_means = {s: [] for s in self.sides}  # history of ROM window means
        self.progressive_drop_streak = {s: 0 for s in self.sides}  # worsening streak (ROM)

        # per-side rep state
        self.state = {s: "down" for s in self.sides}
        self.rep_min = {s: None for s in self.sides}
        self.rep_max = {s: None for s in self.sides}

        # NEW: per-side rep counts
        self.rep_count = {s: 0 for s in self.sides}

        # posture timers (extreme fatigue: hands on hips/knees)
        self.hips_timer = {s: None for s in self.sides}
        self.knees_timer = {s: None for s in self.sides}

        # ----- angle smoothing & angular velocity (per side) -----
        self.angle_ema = {s: None for s in self.sides}  # smoothed angle (deg)
        self.prev_angle = {s: None for s in self.sides}  # previous smoothed angle (deg)
        self.prev_time = {s: start_time for s in self.sides}
        self.ang_vel = {s: None for s in self.sides}  # current angular velocity (deg/s)

        # smoothing + velocity config
        self.VEL_ALPHA = 0.3  # EMA smoothing factor for angle
        self.VEL_WINDOW_SIZE = 30  # frames (~2 s at 15 fps)
        self.vel_window = {s: [] for s in self.sides}  # sliding window of ω (if needed later)

        # ----- peak concentric velocity (PCV) per rep -----
        self.current_rep_pcv = {s: None for s in self.sides}
        self.pcv_history = {s: [] for s in self.sides}

        # ----- velocity baseline and windows -----
        self.vel_baseline_pcv = {s: None for s in self.sides}
        self.vel_baseline_ready = {s: False for s in self.sides}
        self.vel_window_reps = {s: [] for s in self.sides}
        self.vel_window_means = {s: [] for s in self.sides}
        self.vel_loss_history = {s: [] for s in self.sides}
        self.vel_loss_current = {s: None for s in self.sides}

        # velocity thresholds (percent loss vs baseline PCV)
        self.VEL_ONSET_PCT = 10.0  # onset around 10% loss
        self.VEL_PROGRESS_PCT = 25.0  # more severe loss 25%

    def _fatigue_drop_pct(self, baseline, current):
        if baseline is None or current is None or baseline <= 1e-6:
            return None
        return 100.0 * (baseline - current) / baseline

    # ---------- main processing ----------
    def process_front_landmarks(self, lm_front, frame_shape, metric_points=None):
        h_f, w_f = frame_shape[:2]
        elapsed = time.time() - self.start_time

        # init per-frame containers
        abduction_angles = {s: None for s in self.sides}
        hand_on_hips = {s: False for s in self.sides}
        hand_on_knees = {s: False for s in self.sides}
        fatigue_flag = {s: False for s in self.sides}
        fatigue_progress_flag = {s: False for s in self.sides}
        extreme_fatigue = {s: False for s in self.sides}
        drop_pct = {s: None for s in self.sides}
        baseline_val = {s: None for s in self.sides}
        current_val = {s: None for s in self.sides}
        baseline_counts = {s: len(self.baseline_roms[s]) for s in self.sides}
        ang_velocity = {s: None for s in self.sides}
        vel_loss = {s: None for s in self.sides}

        # NEW: rep counts + one-frame rep event pulse
        rep_counts = {s: self.rep_count[s] for s in self.sides}
        rep_event = {s: False for s in self.sides}

        # if no pose this frame, just return the empty data
        if lm_front is None:
            return (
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
                rep_counts,   # NEW
                rep_event,    # NEW
            )

        # --- compute abduction angles per side ---
        for s in self.sides:
            ang3d = None
            if metric_points is not None:
                ang3d = shoulder_abduction_angle_3d(metric_points, side=s)

            if ang3d is not None:
                abduction_angles[s] = ang3d
            else:
                abduction_angles[s] = shoulder_abduction_angle_xy(lm_front, w_f, h_f, side=s)

        # --- smooth angle & compute angular velocity (deg/s) ---
        now_global = time.time()

        for s in self.sides:
            raw_ang = abduction_angles[s]
            if raw_ang is None:
                continue

            # 1) EMA smoothing on angle
            if self.angle_ema[s] is None:
                self.angle_ema[s] = raw_ang
            else:
                self.angle_ema[s] = (
                    self.VEL_ALPHA * raw_ang
                    + (1.0 - self.VEL_ALPHA) * self.angle_ema[s]
                )
            sm_ang = self.angle_ema[s]

            # 2) time delta
            prev_t = self.prev_time[s]
            dt = now_global - prev_t if prev_t is not None else None

            if dt is not None and dt > 1e-3 and self.prev_angle[s] is not None:
                dtheta = sm_ang - self.prev_angle[s]

                # clamp out ridiculous jumps (tracking glitches)
                if abs(dtheta) < 25.0:
                    omega = dtheta / dt  # deg/s
                    self.ang_vel[s] = omega
                    ang_velocity[s] = omega

                    vw = self.vel_window[s]
                    vw.append(omega)
                    if len(vw) > self.VEL_WINDOW_SIZE:
                        vw.pop(0)

            # update previous state
            self.prev_angle[s] = sm_ang
            self.prev_time[s] = now_global

        # --- hands on hips / knees detection (unchanged: MP normalized coords) ---
        right_wrist = to_np(lm_front[16])
        right_hip = to_np(lm_front[24])
        right_knee = to_np(lm_front[26])

        left_wrist = to_np(lm_front[15])
        left_hip = to_np(lm_front[23])
        left_knee = to_np(lm_front[25])

        # right side
        hand_on_hips["right"] = np.linalg.norm(right_wrist - right_hip) < 0.1
        hand_on_knees["right"] = (
            abs(right_wrist[1] - right_knee[1]) < 0.5 and right_wrist[1] >= right_hip[1]
        )

        # left side
        hand_on_hips["left"] = np.linalg.norm(left_wrist - left_hip) < 0.1
        hand_on_knees["left"] = (
            abs(left_wrist[1] - left_knee[1]) < 0.5 and left_wrist[1] >= left_hip[1]
        )

        # ---------------- REP LOGIC (per side) ----------------
        rep_rom = {s: None for s in self.sides}

        for s in self.sides:
            ang = abduction_angles[s]
            if ang is None:
                continue

            if self.state[s] == "down":
                # arm going up (angle getting smaller)
                if ang < self.UP_TH:
                    self.state[s] = "up"
                    self.rep_min[s] = ang
                    self.rep_max[s] = ang

                    # new rep starting -> reset current peak concentric velocity
                    self.current_rep_pcv[s] = None

            elif self.state[s] == "up":
                # update rep min/max within the up phase
                if self.rep_min[s] is None or self.rep_max[s] is None:
                    self.rep_min[s] = ang
                    self.rep_max[s] = ang

                # track both ends (FIX: rep_max must update too)
                if ang < self.rep_min[s]:
                    self.rep_min[s] = ang
                if ang > self.rep_max[s]:
                    self.rep_max[s] = ang

                # ----- update peak concentric velocity (PCV) during "up" phase -----
                omega = ang_velocity[s]
                # concentric phase: arm going up -> angle decreasing -> ω < 0
                if omega is not None and omega < 0.0:
                    speed = abs(omega)  # deg/s
                    if self.current_rep_pcv[s] is None:
                        self.current_rep_pcv[s] = speed
                    else:
                        if speed > self.current_rep_pcv[s]:
                            self.current_rep_pcv[s] = speed

                # detect end of rep when arm goes back down past DOWN_TH
                if ang > self.DOWN_TH:
                    # arm returned down -> rep complete
                    self.state[s] = "down"

                    if self.rep_min[s] is not None and self.rep_max[s] is not None:
                        rep_rom[s] = self.rep_max[s] - self.rep_min[s]
                        print(f"[{s}] New Rep ROM Detected: {rep_rom[s]:.2f}")

                        # NEW: count rep and emit a one-frame pulse
                        self.rep_count[s] += 1
                        rep_counts[s] = self.rep_count[s]
                        rep_event[s] = True

                    # freeze current rep's PCV into history
                    if self.current_rep_pcv[s] is not None:
                        self.pcv_history[s].append(self.current_rep_pcv[s])
                        print(f"[{s}] New Rep PCV: {self.current_rep_pcv[s]:.2f} deg/s")

                        # ---- Velocity baseline establishment (first BASELINE_REPS PCVs) ----
                        if not self.vel_baseline_ready[s]:
                            if len(self.pcv_history[s]) >= self.BASELINE_REPS:
                                baseline_pcv = float(
                                    np.mean(self.pcv_history[s][:self.BASELINE_REPS])
                                )
                                self.vel_baseline_pcv[s] = baseline_pcv
                                self.vel_baseline_ready[s] = True
                                print(f"[{s}] Velocity baseline established (PCV): {baseline_pcv:.2f} deg/s")

                        # ---- Velocity windows (only after baseline PCV is ready) ----
                        if self.vel_baseline_ready[s] and elapsed > 5:
                            self.vel_window_reps[s].append(self.current_rep_pcv[s])

                            if len(self.vel_window_reps[s]) >= self.WINDOW_REPS:
                                v_mean = float(np.mean(self.vel_window_reps[s]))
                                self.vel_window_means[s].append(v_mean)
                                self.vel_window_reps[s].clear()

                                v_base = self.vel_baseline_pcv[s]
                                if v_base is not None and v_base > 1e-6:
                                    vel_loss_val = 100.0 * (v_base - v_mean) / v_base
                                    self.vel_loss_history[s].append(vel_loss_val)
                                    self.vel_loss_current[s] = vel_loss_val
                                    vel_loss[s] = vel_loss_val
                                    print(
                                        f"[{s}] New velocity window mean: {v_mean:.2f} deg/s, "
                                        f"Velocity loss: {vel_loss_val:.2f}%"
                                    )

                    # reset for next rep
                    self.rep_min[s], self.rep_max[s] = None, None
                    self.current_rep_pcv[s] = None

        # ---------- BASELINE & WINDOW (ROM, per side) ----------
        window_completed = {s: False for s in self.sides}

        for s in self.sides:
            if rep_rom[s] is not None and rep_rom[s] > 0 and elapsed > 5:
                if not self.baseline_ready[s]:
                    self.baseline_roms[s].append(rep_rom[s])
                    print(f"[{s}] Baseline (ROM) collecting: {len(self.baseline_roms[s])}/{self.BASELINE_REPS}")
                    if len(self.baseline_roms[s]) >= self.BASELINE_REPS:
                        self.baseline_ready[s] = True
                        print(f"[{s}] ROM baseline established: {self.baseline_roms[s]}")
                else:
                    self.window_reps[s].append(rep_rom[s])
                    if len(self.window_reps[s]) >= self.WINDOW_REPS:
                        w_mean = float(np.mean(self.window_reps[s]))
                        self.window_means[s].append(w_mean)
                        self.window_reps[s].clear()
                        window_completed[s] = True
                        print(f"[{s}] New ROM window mean: {w_mean:.2f} deg")

        # 2) compute ROM baseline stats and ROM-based fatigue logic from ROM window means
        rom_fatigue_flag = {s: False for s in self.sides}
        rom_fatigue_progress = {s: False for s in self.sides}

        for s in self.sides:
            if self.baseline_ready[s] and len(self.baseline_roms[s]) > 0:
                baseline_val[s] = float(np.mean(self.baseline_roms[s]))

                if len(self.window_means[s]) > 0:
                    current_val[s] = float(self.window_means[s][-1])

                    if current_val[s] < baseline_val[s] * (1.0 - self.DROP_PCT):
                        rom_fatigue_flag[s] = True

                    if window_completed[s] and len(self.window_means[s]) >= 2:
                        prev_val = float(self.window_means[s][-2])

                        if current_val[s] < prev_val * (1.0 - self.PROG_DROP_PCT):
                            self.progressive_drop_streak[s] += 1
                        else:
                            self.progressive_drop_streak[s] = 0

                    if rom_fatigue_flag[s] and self.progressive_drop_streak[s] >= 2:
                        rom_fatigue_progress[s] = True

                drop_pct[s] = self._fatigue_drop_pct(baseline_val[s], current_val[s])

        # ---------- COMBINE ROM + VELOCITY INTO FATIGUE FLAGS ----------
        for s in self.sides:
            vloss = vel_loss[s]
            if vloss is None:
                vloss = self.vel_loss_current[s]
                if vloss is not None:
                    vel_loss[s] = vloss

            vel_onset = vloss is not None and vloss >= self.VEL_ONSET_PCT
            vel_progress = vloss is not None and vloss >= self.VEL_PROGRESS_PCT

            fatigue_flag[s] = rom_fatigue_flag[s] or vel_onset
            fatigue_progress_flag[s] = rom_fatigue_progress[s] or vel_progress

        return (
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
            rep_counts,  # NEW
            rep_event,   # NEW
        )
