# rep_logger.py
#
# One row per completed squat, which is the unit the analysis actually works
# in. The frame-level ExcelLogger keeps running alongside as the raw record --
# a per-rep file cannot be reconstructed from nothing if a column turns out to
# be missing, but it can always be rebuilt from the frames.
#
# Values are snapshotted at the moment the rep completes. The squat tracker
# recomputes its per-rep signals on each rep boundary, so that snapshot IS the
# value for the rep just finished, not an average over it.

from __future__ import annotations

import os
import time

from openpyxl import Workbook

# Column order is fixed so files from different sessions line up when stacked.
COLUMNS = [
    ("participant", "participant id, as typed at startup"),
    ("condition", "baseline | bar | avatar"),
    ("rep", "participant rep number, 1-based"),
    ("t_rel_s", "seconds since tracking started"),
    ("rep_seconds", "duration of this rep"),

    ("fatigue_unsticky", "fatigue score, free to rise and fall"),
    ("fatigue_sticky", "high-water mark, what the health bar showed"),
    ("stage", "0 none, 1 warn, 2 fatigued, 3 stop"),

    ("squat_score", "movement-level fatigue score, 0-1"),
    ("depth_loss_pct", "depth lost vs this person's baseline"),
    ("vel_loss_pct", "ascent velocity lost vs baseline"),
    ("tempo_gain_pct", "how much slower than baseline"),
    ("coupling_r", "hip-shoulder timing correlation"),
    ("coupling_drop", "drop in that correlation from baseline"),
    ("lean_loss_pct", "trunk lean change"),
    ("valgus_loss_pct", "knee cave change"),
    ("asymmetry_deg", "left-right difference"),

    ("trunk_score", "trunk contribution to fatigue"),
    ("knee_angle_deg", "knee angle at the moment the rep closed"),
    ("hip_angle_deg", "hip angle at the moment the rep closed"),

    ("baseline_ready", "FALSE means the signals had no reference yet"),
    ("score_confident", "FALSE means the score used too few signals"),
    ("weight_available", "fraction of signal weight that had a baseline"),
    ("angle_source", "front or side camera"),
]


class RepLogger:
    """Appends one row per completed rep, flushing after each."""

    def __init__(self, out_dir: str, condition: str | None,
                 participant: str, start_time_s: float):
        os.makedirs(out_dir, exist_ok=True)
        self.participant = participant or "unknown"
        self.condition = condition or "unset"
        self.start_time_s = float(start_time_s)

        self.wb = Workbook()
        self.ws = self.wb.active
        self.ws.title = "reps"
        self.ws.append([c for c, _ in COLUMNS])
        # Second row documents each column, so the file explains itself months
        # later without anyone having to find this source file.
        self.ws.append([d for _, d in COLUMNS])

        self.path = os.path.join(
            out_dir, "reps_%s_%s_%s.xlsx"
            % (self.condition, self.participant,
               time.strftime("%Y%m%d_%H%M%S")))
        self.wb.save(self.path)
        self._last_rep = 0

    def maybe_log(self, squat_res: dict | None, now: float,
                  fatigue_unsticky: float, fatigue_sticky: float,
                  stage: int) -> bool:
        """Write a row if a new rep has just completed. Returns True if it did."""
        if not squat_res:
            return False
        rep = int(squat_res.get("rep_count", 0))
        if rep <= self._last_rep:
            return False
        self._last_rep = rep

        def g(key, default=None):
            v = squat_res.get(key, default)
            return "" if v is None else v

        self.ws.append([
            self.participant, self.condition, rep,
            round(now - self.start_time_s, 3), g("rep_seconds"),
            round(float(fatigue_unsticky), 4), round(float(fatigue_sticky), 4),
            int(stage),
            g("score"), g("depth_loss_pct"), g("vel_loss_pct"),
            g("tempo_gain_pct"), g("coupling_r"), g("coupling_drop"),
            g("lean_loss_pct"), g("valgus_loss_pct"), g("asymmetry_deg"),
            g("trunk_score"), g("knee_angle"), g("hip_angle"),
            bool(squat_res.get("baseline_ready")),
            bool(squat_res.get("score_confident")),
            g("weight_available"), g("angle_source"),
        ])
        self.wb.save(self.path)      # a crash must not cost the session
        return True
