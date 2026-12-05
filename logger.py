# excel_logger.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Any, List

from openpyxl import Workbook
from openpyxl.worksheet.worksheet import Worksheet


def _iso_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


@dataclass
class ExcelLoggerConfig:
    out_dir: str = "logs"
    flush_every_n_rows: int = 60
    file_prefix: str = "shoulder_metrics"


class ExcelLogger:
    """
    Shoulder-only Excel logger (explicit L/R fields).
    Creates the .xlsx immediately when instantiated and appends rows during runtime.
    """

    def __init__(self, start_time_s: float, cfg: ExcelLoggerConfig | None = None):
        self.cfg = cfg or ExcelLoggerConfig()
        os.makedirs(self.cfg.out_dir, exist_ok=True)

        self.start_time_s = float(start_time_s)

        self.wb = Workbook()
        self.ws: Worksheet = self.wb.active
        self.ws.title = "metrics"

        self.filepath = os.path.join(
            self.cfg.out_dir,
            f"{self.cfg.file_prefix}_{time.strftime('%Y%m%d_%H%M%S')}.xlsx",
        )

        self._rows_since_flush = 0
        self._write_header()
        self.flush()  # create the file right away

    def _write_header(self) -> None:
        header = [
            "epoch_s",
            "iso_time",
            "t_rel_s",
            "rep_count_shoulder_L",
            "rep_count_shoulder_R",
            "rep_event_shoulder_L",
            "rep_event_shoulder_R",
            "shoulder_abduction_deg_L",
            "shoulder_abduction_deg_R",
            "shoulder_baseline_rom_L",
            "shoulder_baseline_rom_R",
            "shoulder_current_rom_L",
            "shoulder_current_rom_R",
            "shoulder_fatigue_flag_L",
            "shoulder_fatigue_flag_R",
            "elbow_abduction_deg_L",
            "elbow_abduction_deg_R",
            "elbow_baseline_rom_L",
            "elbow_baseline_rom_R",
            "elbow_current_rom_L",
            "elbow_current_rom_R",
            "elbow_fatigue_flag_L",
            "elbow_fatigue_flag_R",
            "trunk_lat_angle_deg",
            "trunk_lat_base_deg",
            "trunk_lat_comp_flag",
            "trunk_lat_delta_mean_deg",
            "trunk_lat_sd_ratio",
            "trunk_lat_score",
            "trunk_flex_angle_deg",
            "trunk_flex_base_deg",
            "trunk_flex_comp_flag",
            "trunk_flex_delta_mean_deg",
            "trunk_flex_sd_ratio",
            "trunk_flex_score",
            "trunk_score",
            "final_fatigue_score",
            # The same score before the "never goes down" rule is applied, plus
            # how much of the signal weight actually had a baseline behind it.
            # final_fatigue_score can only rise, so on its own it cannot show
            # whether a reading was earned or was the high-water mark of one
            # noisy rep. These two columns are what make that checkable.
            "fatigue_score_unsticky",
            "squat_weight_available",
            "squat_score_confident",
            # Which camera the knee/hip angles came from that frame: "side"
            # (preferred) or "front" (fallback). The two carry a small
            # systematic offset, so reps measured different ways are not
            # directly comparable -- filter on this before pooling.
            "squat_angle_source",
            # Squat pacing. The avatar sets the tempo and the participant
            # follows it, so the gap between these two rep counts is the
            # pace-adherence measure.
            "squat_rep_count",
            "squat_depth_loss_pct",
            "squat_vel_loss_pct",
            "squat_rep_seconds",
            "squat_tempo_gain_pct",
            # Hip-shoulder coupling on the ascent: r near 1 when the two rise
            # together, falling as the hips lead and the chest follows late.
            "squat_coupling_r",
            "squat_coupling_drop",
            "squat_lean_loss_pct",
            "squat_valgus_loss_pct",
            "squat_asymmetry_deg",
            "squat_score",
            # Paired front/side measurement of the same sagittal angles, logged
            # per frame so the two cameras can be compared on real
            # participants. Nothing here feeds the score -- the front view
            # remains primary until this data says otherwise.
            "front_knee_angle_deg",
            "front_hip_angle_deg",
            "side_knee_angle_deg",
            "side_knee_vel_deg_s",
            "side_hip_angle_deg",
            "side_trunk_vertical_deg",
            "side_near_leg",
            "knee_angle_front_minus_side_deg",
            "avatar_rep_count",
            "avatar_rep_phase",
            "pace_error_reps",
        ]
        self.ws.append(header)

    def log(
        self,
        *,
        t_now_s: float,
        rep_count_shoulder_L: Optional[int] = None,
        rep_count_shoulder_R: Optional[int] = None,
        rep_event_shoulder_L: Optional[bool] = None,
        rep_event_shoulder_R: Optional[bool] = None,

        shoulder_abduction_deg_L: Optional[float] = None,
        shoulder_abduction_deg_R: Optional[float] = None,
        shoulder_baseline_rom_L: Optional[float] = None,
        shoulder_baseline_rom_R: Optional[float] = None,
        shoulder_current_rom_L: Optional[float] = None,
        shoulder_current_rom_R: Optional[float] = None,
        shoulder_fatigue_flag_L: Optional[Any] = None,  # allow bool/int
        shoulder_fatigue_flag_R: Optional[Any] = None,  # allow bool/int
        elbow_abduction_deg_L: Optional[float] = None,
        elbow_abduction_deg_R: Optional[float] = None,
        elbow_baseline_rom_L: Optional[float] = None,
        elbow_baseline_rom_R: Optional[float] = None,
        elbow_current_rom_L: Optional[float] = None,
        elbow_current_rom_R: Optional[float] = None,
        elbow_fatigue_flag_L: Optional[Any] = None,  # allow bool/int
        elbow_fatigue_flag_R: Optional[Any] = None,  # allow bool/int
        trunk_lat_angle_deg: Optional[float] = None,
        trunk_lat_base_deg: Optional[float] = None,
        trunk_lat_comp_flag: Optional[Any] = None,  # allow bool/int
        trunk_lat_delta_mean_deg: Optional[float] = None,
        trunk_lat_sd_ratio: Optional[float] = None,
        trunk_lat_score: Optional[float] = None,
        trunk_flex_angle_deg: Optional[float] = None,
        trunk_flex_base_deg: Optional[float] = None,
        trunk_flex_comp_flag: Optional[Any] = None,  # allow bool/int
        trunk_flex_delta_mean_deg: Optional[float] = None,
        trunk_flex_sd_ratio: Optional[float] = None,
        trunk_flex_score: Optional[float] = None,
        trunk_score: Optional[float] = None,
        final_fatigue_score: Optional[float] = None,
        fatigue_score_unsticky: Optional[float] = None,
        squat_weight_available: Optional[float] = None,
        squat_score_confident: Optional[Any] = None,
        squat_angle_source: Optional[str] = None,

        squat_rep_count: Optional[int] = None,
        squat_depth_loss_pct: Optional[float] = None,
        squat_vel_loss_pct: Optional[float] = None,
        squat_rep_seconds: Optional[float] = None,
        squat_tempo_gain_pct: Optional[float] = None,
        squat_coupling_r: Optional[float] = None,
        squat_coupling_drop: Optional[float] = None,
        squat_lean_loss_pct: Optional[float] = None,
        squat_valgus_loss_pct: Optional[float] = None,
        squat_asymmetry_deg: Optional[float] = None,
        squat_score: Optional[float] = None,

        front_knee_angle_deg: Optional[float] = None,
        front_hip_angle_deg: Optional[float] = None,
        side_knee_angle_deg: Optional[float] = None,
        side_knee_vel_deg_s: Optional[float] = None,
        side_hip_angle_deg: Optional[float] = None,
        side_trunk_vertical_deg: Optional[float] = None,
        side_near_leg: Optional[str] = None,

        avatar_rep_count: Optional[int] = None,
        avatar_rep_phase: Optional[float] = None,
    ) -> None:
        epoch_s = float(t_now_s)
        t_rel = epoch_s - self.start_time_s

        # Normalize fatigue flags to bool if provided
        fL = bool(shoulder_fatigue_flag_L) if shoulder_fatigue_flag_L is not None else None
        fR = bool(shoulder_fatigue_flag_R) if shoulder_fatigue_flag_R is not None else None

        row: List[Any] = [
            epoch_s,
            _iso_now(),
            t_rel,
            rep_count_shoulder_L,
            rep_count_shoulder_R,
            bool(rep_event_shoulder_L) if rep_event_shoulder_L is not None else None,
            bool(rep_event_shoulder_R) if rep_event_shoulder_R is not None else None,
            shoulder_abduction_deg_L,
            shoulder_abduction_deg_R,
            shoulder_baseline_rom_L,
            shoulder_baseline_rom_R,
            shoulder_current_rom_L,
            shoulder_current_rom_R,
            fL,
            fR,
            elbow_abduction_deg_L,
            elbow_abduction_deg_R,
            elbow_baseline_rom_L,
            elbow_baseline_rom_R,
            elbow_current_rom_L,
            elbow_current_rom_R,
            bool(elbow_fatigue_flag_L) if elbow_fatigue_flag_L is not None else None,
            bool(elbow_fatigue_flag_R) if elbow_fatigue_flag_R is not None else None,
            trunk_lat_angle_deg,
            trunk_lat_base_deg,
            trunk_lat_comp_flag,
            trunk_lat_delta_mean_deg,
            trunk_lat_sd_ratio,
            trunk_lat_score,
            trunk_flex_angle_deg,
            trunk_flex_base_deg,
            trunk_flex_comp_flag,
            trunk_flex_delta_mean_deg,
            trunk_flex_sd_ratio,
            trunk_flex_score,
            trunk_score,
            final_fatigue_score,
            fatigue_score_unsticky,
            squat_weight_available,
            (bool(squat_score_confident)
             if squat_score_confident is not None else None),
            squat_angle_source,
            squat_rep_count,
            squat_depth_loss_pct,
            squat_vel_loss_pct,
            squat_rep_seconds,
            squat_tempo_gain_pct,
            squat_coupling_r,
            squat_coupling_drop,
            squat_lean_loss_pct,
            squat_valgus_loss_pct,
            squat_asymmetry_deg,
            squat_score,
            front_knee_angle_deg,
            front_hip_angle_deg,
            side_knee_angle_deg,
            side_knee_vel_deg_s,
            side_hip_angle_deg,
            side_trunk_vertical_deg,
            side_near_leg,
            # Blank unless both cameras measured the same frame, so the column
            # can be averaged without filtering out one-sided rows first.
            (front_knee_angle_deg - side_knee_angle_deg)
            if (front_knee_angle_deg is not None
                and side_knee_angle_deg is not None) else None,
            avatar_rep_count,
            avatar_rep_phase,
            # Positive == the participant is behind the avatar's pace.
            (avatar_rep_count - (squat_rep_count or 0))
            if avatar_rep_count is not None else None,
        ]

        self.ws.append(row)
        self._rows_since_flush += 1

        if self._rows_since_flush >= self.cfg.flush_every_n_rows:
            self.flush()

    def flush(self) -> None:
        self.wb.save(self.filepath)
        self._rows_since_flush = 0

    def close(self) -> None:
        self.flush()
