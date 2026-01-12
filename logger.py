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
