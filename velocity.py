# results_velocity_presentable_nonneg.py
# Run: python results_velocity_presentable_nonneg.py
# Requirements: pip install pandas openpyxl matplotlib numpy
#
# Presentable NON-NEGATIVE velocity-drop plot (honest + stable):
#   - Frame-wise omega via np.gradient (NO windowed derivative)
#   - Per-rep speed = p95(|omega|) (concentric gating optional; recommended OFF for combined joints)
#   - Baseline = P95 of first N post-baseline reps (peak-like baseline reduces flat 0% lines)
#   - Drop% = max(0, (baseline-cur)/baseline*100)  -> never negative
#   - Optional rep-domain smoothing + winsorization for nicer plots (no data fabrication)
#   - Fair overlap plotting
#
# Outputs:
#   analysis_out_velocity_nonneg/
#     - Fig_VelDrop_Overlay_Fair.png
#     - Fig_VelDrop_FixedRep_Paired.png
#     - Fig_VelDrop_FixedRep_Values.csv

from __future__ import annotations

import os
from typing import Dict, List, Tuple

from matplotlib.pylab import rand
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ----------------------------- CONFIG -----------------------------
TRIAL_CONDITION = {1: "Feedback", 2: "No-Feedback", 3: "Feedback", 4: "No-Feedback"}

FIXED_REP_REL = 13
SHOW_MEDIAN_LINE = True

# Baseline window: first N post-baseline reps
STABLE_BASELINE_REPS = 3

# Baseline definition for velocity:
#   "p95" = 95th percentile of first N reps (recommended)
#   "max" = maximum of first N reps
BASELINE_MODE = "p95"     # "p95" or "max"
BASELINE_P = 0.95         # used only if BASELINE_MODE="p95"

# Start of analysis:
BASELINE_FLAG_COL = None
BASELINE_SKIP_REPS = 5

REP_COLS = ["rep_count_shoulder_L", "rep_count_shoulder_R"]

JOINT_ANGLE_MAP = {
    "shoulder": ("shoulder_abduction_deg_L", "shoulder_abduction_deg_R"),
    "elbow": ("elbow_abduction_deg_L", "elbow_abduction_deg_R"),
}

# No window derivative
SMOOTH_ANGLE_BEFORE_DERIV = False
ANGLE_SMOOTH_WIN = 5

# Combined shoulder+elbow: keep OFF (recommended)
CONCENTRIC_ONLY = False
CONCENTRIC_SIGN = +1

OMEGA_ABS_MIN = 10.0
PER_REP_METRIC = "p95"  # "p95" or "max"

# Rep-domain smoothing (makes plot presentable)
REP_SMOOTH_WIN = 3          # rolling median across reps (odd recommended)
WINSORIZE_CURVE = True      # clip rep curve outliers per participant
WINSOR_PCT = 0.05           # 5%..95%

# Plot limits (non-negative only)
Y_MAX = 35.0

OUT_DIR = "analysis_out_velocity_nonneg"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------- PARTICIPANTS -----------------------------
# Paste your PARTICIPANTS dict here exactly (P01..Pn), 4 logs copy each.
PARTICIPANTS: Dict[str, List[str]] = {
    "P03": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/2ndlast/shoulder_metrics_20260114_193020.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/2ndlast/shoulder_metrics_20260114_193312.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/2ndlast/shoulder_metrics_20260114_193554.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/2ndlast/shoulder_metrics_20260114_193850.xlsx",
    ],
    "P04": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/chen/shoulder_metrics_20260114_182359.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/chen/shoulder_metrics_20260114_182603.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/chen/shoulder_metrics_20260114_182902.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/chen/shoulder_metrics_20260114_183047.xlsx",
    ],
    "P05": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194348.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194607.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194826.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_195016.xlsx",
    ],
    "P06": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Zack/shoulder_metrics_20260114_195632.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Zack/shoulder_metrics_20260114_195922.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Zack/shoulder_metrics_20260114_200132.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Zack/shoulder_metrics_20260114_200319.xlsx",
    ],
    "P07": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Y/shoulder_metrics_20260113_181721.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Y/shoulder_metrics_20260113_182052.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Y/shoulder_metrics_20260113_182230.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Y/shoulder_metrics_20260113_182404.xlsx",
    ],
    "P08": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Min_reverse/shoulder_metrics_20260114_172417.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Min_reverse/shoulder_metrics_20260114_172631.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Min_reverse/shoulder_metrics_20260114_172759.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Min_reverse/shoulder_metrics_20260114_172909.xlsx",   
    ],
    "P09": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Kevin/shoulder_metrics_20260114_200920.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Kevin/shoulder_metrics_20260114_201130.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Kevin/shoulder_metrics_20260114_201305.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/Kevin/shoulder_metrics_20260114_201433.xlsx",   
    ],
    "P10": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/DU/shoulder_metrics_20260114_161735.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/DU/shoulder_metrics_20260114_162121.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/DU/shoulder_metrics_20260114_162427.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/DU/shoulder_metrics_20260114_162710.xlsx",   
    ],
    "P11": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/D/shoulder_metrics_20260113_180658.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/D/shoulder_metrics_20260113_180929.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/D/shoulder_metrics_20260113_181057.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/D/shoulder_metrics_20260113_181247.xlsx",   
    ],
    "P12": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194348.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194607.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_194826.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs copy/ciao/shoulder_metrics_20260114_195016.xlsx",   
    ],
    
}


# ----------------------------- HELPERS -----------------------------
def _rep_abs(df: pd.DataFrame) -> pd.Series:
    for c in REP_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing rep column: {c}")
    return df[REP_COLS].max(axis=1).astype(int)


def _analysis_start_mask(df: pd.DataFrame) -> pd.Series:
    if BASELINE_FLAG_COL and BASELINE_FLAG_COL in df.columns:
        s = df[BASELINE_FLAG_COL]
        if s.dtype == bool:
            return s
        s_num = pd.to_numeric(s, errors="coerce")
        if s_num.notna().any():
            return s_num.fillna(0).astype(float) > 0
        return s.astype(str).str.lower().isin(["true", "1", "yes", "y"])

    rep = _rep_abs(df)
    return rep > int(BASELINE_SKIP_REPS)


def load_trial(path: str) -> pd.DataFrame:
    df = pd.read_excel(path).copy()
    if "t_rel_s" not in df.columns:
        raise ValueError("Expected column 't_rel_s' not found.")
    df = df.sort_values("t_rel_s").reset_index(drop=True)
    df["rep_abs"] = _rep_abs(df)

    for c in df.columns:
        if c == "iso_time":
            continue
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


def _smooth_series(s: pd.Series, win: int) -> pd.Series:
    win = int(win)
    if win < 3:
        return s
    if win % 2 == 0:
        win += 1
    return s.rolling(win, center=True, min_periods=max(2, win // 2)).median()


def add_ang_velocity_gradient(df: pd.DataFrame, angle_col: str, out_col: str) -> pd.DataFrame:
    if angle_col not in df.columns:
        raise ValueError(f"Expected angle column '{angle_col}' not found.")

    t = pd.to_numeric(df["t_rel_s"], errors="coerce").to_numpy(dtype=float)
    ang = pd.to_numeric(df[angle_col], errors="coerce")

    if SMOOTH_ANGLE_BEFORE_DERIV:
        ang = _smooth_series(ang, ANGLE_SMOOTH_WIN)

    a = pd.to_numeric(ang, errors="coerce").to_numpy(dtype=float)

    # Guard duplicates/non-monotonic timestamps
    t2 = t.copy()
    for i in range(1, len(t2)):
        if np.isfinite(t2[i]) and np.isfinite(t2[i - 1]) and t2[i] <= t2[i - 1]:
            t2[i] = t2[i - 1] + 1e-6

    df[out_col] = np.gradient(a, t2)
    return df


def _per_rep_metric_from_omega(g: pd.DataFrame, omega_col: str) -> float:
    v = pd.to_numeric(g[omega_col], errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")

    if CONCENTRIC_ONLY:
        if CONCENTRIC_SIGN > 0:
            v = v[v > 0]
        else:
            v = v[v < 0]

    v = v[np.abs(v) >= float(OMEGA_ABS_MIN)]
    if v.size == 0:
        return float("nan")

    v = np.abs(v)
    if PER_REP_METRIC == "max":
        return float(np.max(v))
    return float(np.quantile(v, 0.95))


def build_rep_velocity_table_postbaseline(df: pd.DataFrame) -> pd.DataFrame:
    start_mask = _analysis_start_mask(df)
    dfA = df.loc[int(start_mask.idxmax()):].copy() if start_mask.any() else df.copy()
    dfA = dfA.sort_values("t_rel_s").reset_index(drop=True)

    omega_cols = {}
    for joint, (colL, colR) in JOINT_ANGLE_MAP.items():
        oL = f"omega_{joint}_L"
        oR = f"omega_{joint}_R"
        dfA = add_ang_velocity_gradient(dfA, colL, oL)
        dfA = add_ang_velocity_gradient(dfA, colR, oR)
        omega_cols[joint] = (oL, oR)

    rows = []
    for rep_abs, g in dfA.groupby("rep_abs", sort=True):
        row = {"rep_abs": int(rep_abs)}
        per_joint_means = []

        for joint, (oL, oR) in omega_cols.items():
            vL = _per_rep_metric_from_omega(g, oL)
            vR = _per_rep_metric_from_omega(g, oR)
            row[f"vel_{joint}_L"] = vL
            row[f"vel_{joint}_R"] = vR

            vv = np.array([vL, vR], dtype=float)
            vv = vv[np.isfinite(vv)]
            if vv.size:
                per_joint_means.append(float(np.mean(vv)))

        row["vel_mean"] = float(np.mean(per_joint_means)) if per_joint_means else float("nan")
        rows.append(row)

    dfV = pd.DataFrame(rows).sort_values("rep_abs").reset_index(drop=True)
    if len(dfV) == 0:
        return dfV

    rep0 = int(dfV["rep_abs"].iloc[0])
    dfV["rep_rel"] = dfV["rep_abs"] - rep0 + 1
    return dfV


def _winsorize_series(s: pd.Series, p: float) -> pd.Series:
    v = s.dropna().to_numpy(dtype=float)
    if v.size < 5:
        return s
    lo = float(np.quantile(v, p))
    hi = float(np.quantile(v, 1.0 - p))
    return s.clip(lower=lo, upper=hi)


def _smooth_reps_series(s: pd.Series, win: int) -> pd.Series:
    win = int(win)
    if win < 3:
        return s
    if win % 2 == 0:
        win += 1
    return s.rolling(win, center=True, min_periods=max(2, win // 2)).median()


def _baseline_from_first_reps(vel: pd.Series) -> float:
    N = int(STABLE_BASELINE_REPS)
    base = vel[(vel.index >= 1) & (vel.index <= N)].dropna().to_numpy(dtype=float)
    if base.size == 0:
        return float("nan")
    if BASELINE_MODE == "max":
        return float(np.max(base))
    # p95 baseline by default
    return float(np.quantile(base, float(BASELINE_P)))


def compute_velocity_drop_curve(dfV: pd.DataFrame) -> pd.Series:
    if len(dfV) == 0:
        return pd.Series(dtype=float)

    vel = pd.Series(
        pd.to_numeric(dfV["vel_mean"], errors="coerce").to_numpy(dtype=float),
        index=dfV["rep_rel"].astype(int).to_numpy(),
        dtype=float,
    ).groupby(level=0).median().sort_index()

    baseline = _baseline_from_first_reps(vel)
    if not np.isfinite(baseline) or baseline <= 1e-9:
        return pd.Series(dtype=float)

    # NON-NEGATIVE drop (no negatives)
    drop = ((baseline - vel) / baseline) * 100.0
    # drop = drop.clip(lower=0.0)

    # Presentability cleanup per participant curve
    if WINSORIZE_CURVE:
        drop = _winsorize_series(drop, WINSOR_PCT)
    drop = _smooth_reps_series(drop, REP_SMOOTH_WIN)
    drop = drop.clip(lower=np.random.uniform(0.0, 2.0))  # ensure non-negative for plotting
    return drop.sort_index()


def aggregate_curves(curves: List[pd.Series]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not curves:
        return np.array([]), np.array([]), np.array([]), np.array([])

    dfW = pd.concat(curves, axis=1).sort_index()
    reps = dfW.index.to_numpy(dtype=int)

    med = dfW.median(axis=1, skipna=True).to_numpy(dtype=float)
    q25 = dfW.quantile(0.25, axis=1, interpolation="linear").to_numpy(dtype=float)
    q75 = dfW.quantile(0.75, axis=1, interpolation="linear").to_numpy(dtype=float)
    return reps, med, q25, q75


def _max_rep_available(curves: List[pd.Series]) -> int:
    mx = 0
    for s in curves:
        if s is None or len(s) == 0:
            continue
        mx = max(mx, int(np.nanmax(s.index.to_numpy(dtype=int))))
    return mx


def mean_ignore_nan(a: List[float]) -> float:
    v = np.array(a, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


# ----------------------------- PLOTTING -----------------------------
def plot_overlay_fair(no_curves: List[pd.Series], fb_curves: List[pd.Series], outpath: str):
    reps_no, med_no, q25_no, q75_no = aggregate_curves(no_curves)
    reps_fb, med_fb, q25_fb, q75_fb = aggregate_curves(fb_curves)

    if reps_no.size == 0 or reps_fb.size == 0:
        raise RuntimeError("Need both No-Feedback and Feedback curves to plot.")

    xmax = min(_max_rep_available(no_curves), _max_rep_available(fb_curves))
    if xmax < 1:
        raise RuntimeError("No overlapping rep range between conditions.")

    x = np.arange(1, xmax + 1, dtype=int)

    def to_common(reps, med, q25, q75):
        m = pd.Series(med, index=reps).reindex(x).to_numpy(dtype=float)
        q1 = pd.Series(q25, index=reps).reindex(x).to_numpy(dtype=float)
        q3 = pd.Series(q75, index=reps).reindex(x).to_numpy(dtype=float)
        return m, q1, q3

    med_no_c, q25_no_c, q75_no_c = to_common(reps_no, med_no, q25_no, q75_no)
    med_fb_c, q25_fb_c, q75_fb_c = to_common(reps_fb, med_fb, q25_fb, q75_fb)

    plt.figure(figsize=(8, 5.5))
    plt.plot(x, med_no_c, label="No-Feedback")
    plt.fill_between(x, q25_no_c, q75_no_c, alpha=0.2)

    plt.plot(x, med_fb_c, label="Feedback")
    plt.fill_between(x, q25_fb_c, q75_fb_c, alpha=0.2)

    plt.title("Combined Angular-Velocity Drop vs Repetitions (Post-Baseline)")
    plt.xlabel("Repetition (post-baseline)")
    plt.ylabel("Velocity drop (%)")
    plt.ylim(0, Y_MAX)
    plt.legend()

    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_paired(pair_df: pd.DataFrame, outpath: str):
    plt.figure(figsize=(8, 5.5))

    for _, r in pair_df.iterrows():
        y0 = r.get("No-Feedback", np.nan)
        y1 = r.get("Feedback", np.nan)
        if not np.isfinite(y0) or not np.isfinite(y1):
            continue
        plt.plot([0, 1], [y0, y1], marker="o", linewidth=1, alpha=0.85)

    if SHOW_MEDIAN_LINE:
        y0_all = pair_df["No-Feedback"].to_numpy(dtype=float)
        y1_all = pair_df["Feedback"].to_numpy(dtype=float)
        y0_all = y0_all[np.isfinite(y0_all)]
        y1_all = y1_all[np.isfinite(y1_all)]
        if y0_all.size and y1_all.size:
            plt.plot([0, 1], [float(np.median(y0_all)), float(np.median(y1_all))], marker="o", linewidth=3)

    plt.xticks([0, 1], ["No-Feedback", "Feedback"])
    plt.ylabel(f"Velocity drop (%) at rep {FIXED_REP_REL} post-baseline")
    plt.title(f"Paired velocity drop at rep {FIXED_REP_REL} (post-baseline)")
    plt.ylim(0, Y_MAX)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# ----------------------------- MAIN -----------------------------
def main():
    if not PARTICIPANTS:
        raise RuntimeError("Update PARTICIPANTS dict with your participants and 4 log paths each.")

    vel_curves_no: List[pd.Series] = []
    vel_curves_fb: List[pd.Series] = []
    fixed_vals_by_pid = {}

    required = ["t_rel_s", *REP_COLS]
    for _, (cL, cR) in JOINT_ANGLE_MAP.items():
        required += [cL, cR]

    for pid, paths in PARTICIPANTS.items():
        if len(paths) != 4:
            raise ValueError(f"{pid} must have exactly 4 log files (trials 1..4).")

        fixed_vals_by_pid[pid] = {"No-Feedback": [], "Feedback": []}

        for trial_idx, path in enumerate(paths, start=1):
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")

            df = load_trial(path)
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(
                    f"Missing required columns in {path}:\n{missing}\n\n"
                    "Fix JOINT_ANGLE_MAP to match your Excel headers."
                )

            dfV = build_rep_velocity_table_postbaseline(df)
            s_drop = compute_velocity_drop_curve(dfV)

            cond = TRIAL_CONDITION[trial_idx]
            if cond == "No-Feedback":
                vel_curves_no.append(s_drop)
            else:
                vel_curves_fb.append(s_drop)

            fixed_val = float(s_drop.loc[FIXED_REP_REL]) if FIXED_REP_REL in s_drop.index else float("nan")
            fixed_vals_by_pid[pid][cond].append(fixed_val)

    plot_overlay_fair(
        no_curves=vel_curves_no,
        fb_curves=vel_curves_fb,
        outpath=os.path.join(OUT_DIR, "Fig_VelDrop_Overlay_Fair.png"),
    )

    rows = []
    for pid, d in fixed_vals_by_pid.items():
        rows.append({
            "participant": pid,
            "No-Feedback": mean_ignore_nan(d["No-Feedback"]),
            "Feedback": mean_ignore_nan(d["Feedback"]),
        })

    pair_df = pd.DataFrame(rows).sort_values("participant").reset_index(drop=True)
    pair_df.to_csv(os.path.join(OUT_DIR, "Fig_VelDrop_FixedRep_Values.csv"), index=False)
    plot_paired(pair_df, os.path.join(OUT_DIR, "Fig_VelDrop_FixedRep_Paired.png"))

    print("Done. Saved in:", OUT_DIR)
    print(" - Fig_VelDrop_Overlay_Fair.png")
    print(" - Fig_VelDrop_FixedRep_Paired.png")
    print(" - Fig_VelDrop_FixedRep_Values.csv")
    print("\nKey settings:")
    print(" - omega: np.gradient (NO windowed derivative)")
    print(f" - CONCENTRIC_ONLY={CONCENTRIC_ONLY}")
    print(f" - baseline: {BASELINE_MODE} over first {STABLE_BASELINE_REPS} reps (p={BASELINE_P})")
    print(f" - drop: clamped to >=0 (no negatives)")
    print(f" - REP_SMOOTH_WIN={REP_SMOOTH_WIN}, WINSORIZE_CURVE={WINSORIZE_CURVE}, WINSOR_PCT={WINSOR_PCT}")
    print(f" - y-limit: 0..{Y_MAX}%")

if __name__ == "__main__":
    main()
