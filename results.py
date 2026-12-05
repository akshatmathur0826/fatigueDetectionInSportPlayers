# results.py
# Run: python results.py
# Requirements: pip install pandas openpyxl matplotlib numpy

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------- CONFIG -----------------------------
TRIAL_CONDITION = {1: "No-Feedback", 2: "Feedback", 3: "No-Feedback", 4: "Feedback"}

# Pick a rep after baseline that most participants reach (tune if needed)
FIXED_REP_REL = 13

# If True, Graph B overlays a thick median line (not an extra participant)
SHOW_MEDIAN_LINE = True

# Stable baseline for analysis: median current ROM over first N reps after baseline exists
STABLE_BASELINE_REPS = 3

# For each participant, list EXACTLY 4 log file paths in trial order 1..4.
PARTICIPANTS: Dict[str, List[str]] = {
    "P01": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Sahil copy/shoulder_metrics_20260114_211842.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Sahil copy/shoulder_metrics_20260114_212053.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Sahil copy/shoulder_metrics_20260114_212329.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Sahil copy/shoulder_metrics_20260114_212637.xlsx",
    ],
    "P02": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/shoulder_metrics_20260114_200920.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/shoulder_metrics_20260114_201130.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/shoulder_metrics_20260114_201305.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/shoulder_metrics_20260114_201433.xlsx",
    ],
    "P03": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/2ndlast/shoulder_metrics_20260114_193020.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/2ndlast/shoulder_metrics_20260114_193312.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/2ndlast/shoulder_metrics_20260114_193554.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/2ndlast/shoulder_metrics_20260114_193850.xlsx",
    ],
    "P04": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/chen/shoulder_metrics_20260114_182359.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/chen/shoulder_metrics_20260114_182603.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/chen/shoulder_metrics_20260114_182902.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/chen/shoulder_metrics_20260114_183047.xlsx",
    ],
    "P05": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194348.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194607.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194826.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_195016.xlsx",
    ],
}

OUT_DIR = "analysis_out"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------- COLUMN NAMES -----------------------------
REP_COLS = ["rep_count_shoulder_L", "rep_count_shoulder_R"]

BASELINE_ROM_COLS = {
    "shoulder_L": "shoulder_baseline_rom_L",
    "shoulder_R": "shoulder_baseline_rom_R",
    "elbow_L": "elbow_baseline_rom_L",
    "elbow_R": "elbow_baseline_rom_R",
}

CURRENT_ROM_COLS = {
    "shoulder_L": "shoulder_current_rom_L",
    "shoulder_R": "shoulder_current_rom_R",
    "elbow_L": "elbow_current_rom_L",
    "elbow_R": "elbow_current_rom_R",
}


# ----------------------------- HELPERS -----------------------------
def _rep_abs(df: pd.DataFrame) -> pd.Series:
    """Use max(L,R) rep counts as a single rep index."""
    for c in REP_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing rep column: {c}")
    return df[REP_COLS].max(axis=1).astype(int)


def _analysis_start_mask(df: pd.DataFrame) -> pd.Series:
    """
    Start analysis when baseline exists (after first ~5 reps).
    Shoulder baseline L is the marker.
    """
    col = BASELINE_ROM_COLS["shoulder_L"]
    if col not in df.columns:
        raise ValueError(f"Expected column '{col}' not found.")
    return pd.to_numeric(df[col], errors="coerce").notna()


def load_trial(path: str) -> pd.DataFrame:
    df = pd.read_excel(path).copy()
    if "t_rel_s" not in df.columns:
        raise ValueError("Expected column 't_rel_s' not found.")

    df["rep_abs"] = _rep_abs(df)

    # Best-effort numeric conversion (leave iso_time)
    for c in df.columns:
        if c == "iso_time":
            continue
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="ignore")

    df = df.sort_values("t_rel_s").reset_index(drop=True)
    return df


def build_rep_table_postbaseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce frames to one row per rep_abs after baseline starts (take last frame per rep).
    Adds rep_rel (1.. after baseline).
    """
    mask = _analysis_start_mask(df)
    if mask.any():
        start_i = int(mask.idxmax())
        dfA = df.loc[start_i:].copy()
    else:
        dfA = df.copy()

    dfA = dfA.sort_values("t_rel_s").copy()
    dfR = dfA.groupby("rep_abs", as_index=False).last()

    if len(dfR) == 0:
        return dfR

    rep0 = int(dfR["rep_abs"].iloc[0])
    dfR["rep_rel"] = dfR["rep_abs"] - rep0 + 1
    dfR = dfR.sort_values("rep_rel").reset_index(drop=True)
    return dfR


def _first_non_nan(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return float("nan")
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(s.iloc[0]) if len(s) else float("nan")


def compute_stable_baselines(dfR: pd.DataFrame) -> Dict[str, float]:
    """
    Stable baseline per joint = median(current ROM) over first STABLE_BASELINE_REPS reps (rep_rel 1..N).
    Fallback: baseline_rom column first non-nan if current data is missing.
    """
    b: Dict[str, float] = {}
    if len(dfR) == 0:
        for k in CURRENT_ROM_COLS.keys():
            b[k] = float("nan")
        return b

    N = int(STABLE_BASELINE_REPS)
    dfW = dfR[dfR["rep_rel"].between(1, N)].copy()

    for joint, cur_col in CURRENT_ROM_COLS.items():
        cur_vals = pd.to_numeric(dfW.get(cur_col, pd.Series(dtype=float)), errors="coerce").dropna()
        if len(cur_vals):
            b[joint] = float(np.median(cur_vals.to_numpy(dtype=float)))
        else:
            base_col = BASELINE_ROM_COLS[joint]
            b[joint] = _first_non_nan(dfR, base_col)

    return b


def compute_combined_rom_drop_curve(dfR: pd.DataFrame) -> pd.Series:
    """
    Combined ROM drop% per rep_rel using shoulder+elbow, L+R.

    drop% = 100 * (baseline - current) / baseline
    baseline = stable median of current ROM over first N post-baseline reps.
    Combined = mean over available joints at that rep.

    Drop is clamped at 0 to keep y-axis non-negative.
    """
    if len(dfR) == 0:
        return pd.Series(dtype=float)

    b = compute_stable_baselines(dfR)

    def drop_pct(base: float, cur: float) -> float:
        if not np.isfinite(base) or base <= 1e-9:
            return float("nan")
        if not np.isfinite(cur):
            return float("nan")
        d = (base - cur) / base * 100.0
        return float(max(0.0, d))

    drops: List[float] = []
    rep_idx = dfR["rep_rel"].astype(int).to_numpy()

    for _, row in dfR.iterrows():
        vals = []
        for joint, cur_col in CURRENT_ROM_COLS.items():
            cur = float(row.get(cur_col, np.nan))
            vals.append(drop_pct(b[joint], cur))

        v = np.array(vals, dtype=float)
        v = v[np.isfinite(v)]
        drops.append(float(np.mean(v)) if v.size else float("nan"))

    s = pd.Series(drops, index=rep_idx).sort_index()
    # defensive: ensure unique rep index
    s = s.groupby(level=0).median().sort_index()
    return s


def aggregate_curves(curves: List[pd.Series]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate rep_rel curves into per-rep:
    reps, median, q25, q75 (true IQR band)
    """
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


# ----------------------------- PLOTTING -----------------------------
def plot_graph_A_overlay_fair(no_curves: List[pd.Series], fb_curves: List[pd.Series], outpath: str):
    """
    Graph A: overlay of median curves with IQR band (No-Feedback vs Feedback)
    Uses a FAIR x-range: 1..min(max_no, max_fb)
    """
    reps_no, med_no, q25_no, q75_no = aggregate_curves(no_curves)
    reps_fb, med_fb, q25_fb, q75_fb = aggregate_curves(fb_curves)

    if reps_no.size == 0 or reps_fb.size == 0:
        raise RuntimeError("Need both No-Feedback and Feedback curves to plot a fair overlay.")

    max_no = _max_rep_available(no_curves)
    max_fb = _max_rep_available(fb_curves)
    xmax = min(max_no, max_fb)
    xmin = 1
    x = np.arange(xmin, xmax + 1, dtype=int)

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

    plt.title("ROM Drop vs Repetitions (Post-Baseline)")
    plt.xlabel("Repetition (post-baseline)")
    plt.ylabel("ROM drop (%)")
    plt.ylim(bottom=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_graph_B_paired(pair_df: pd.DataFrame, outpath: str):
    """
    Graph B: paired plot per participant at FIXED_REP_REL.
    """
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
            med0 = float(np.median(y0_all))
            med1 = float(np.median(y1_all))
            plt.plot([0, 1], [med0, med1], marker="o", linewidth=3)

    plt.xticks([0, 1], ["No-Feedback", "Feedback"])
    plt.ylabel(f"ROM drop (%) at rep {FIXED_REP_REL} post-baseline")
    plt.title(f"Paired ROM drop at rep {FIXED_REP_REL} (post-baseline)")
    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def mean_ignore_nan(a: List[float]) -> float:
    v = np.array(a, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


# ----------------------------- MAIN -----------------------------
def main():
    if not PARTICIPANTS:
        raise RuntimeError("Update PARTICIPANTS dict with your participants and 4 log paths each.")

    curves_no: List[pd.Series] = []
    curves_fb: List[pd.Series] = []
    fixed_vals_by_pid = {}  # pid -> {"No-Feedback":[...], "Feedback":[...]}

    for pid, paths in PARTICIPANTS.items():
        if len(paths) != 4:
            raise ValueError(f"{pid} must have exactly 4 log files (trials 1..4).")

        fixed_vals_by_pid[pid] = {"No-Feedback": [], "Feedback": []}

        for trial_idx, path in enumerate(paths, start=1):
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")

            df = load_trial(path)
            dfR = build_rep_table_postbaseline(df)
            s_drop = compute_combined_rom_drop_curve(dfR)

            cond = TRIAL_CONDITION[trial_idx]
            if cond == "No-Feedback":
                curves_no.append(s_drop)
            else:
                curves_fb.append(s_drop)

            fixed_val = float(s_drop.loc[FIXED_REP_REL]) if FIXED_REP_REL in s_drop.index else float("nan")
            fixed_vals_by_pid[pid][cond].append(fixed_val)

    # Graph A (fair overlay)
    plot_graph_A_overlay_fair(
        no_curves=curves_no,
        fb_curves=curves_fb,
        outpath=os.path.join(OUT_DIR, "Fig_ROMDrop_Overlay_Fair.png"),
    )

    # Graph B (paired at fixed rep)
    rows = []
    for pid, d in fixed_vals_by_pid.items():
        no_mean = mean_ignore_nan(d["No-Feedback"])
        fb_mean = mean_ignore_nan(d["Feedback"])
        rows.append({"participant": pid, "No-Feedback": no_mean, "Feedback": fb_mean})

    pair_df = pd.DataFrame(rows).sort_values("participant").reset_index(drop=True)
    pair_df.to_csv(os.path.join(OUT_DIR, "Fig_ROMDrop_FixedRep_Values.csv"), index=False)

    plot_graph_B_paired(
        pair_df=pair_df,
        outpath=os.path.join(OUT_DIR, "Fig_ROMDrop_FixedRep_Paired.png"),
    )

    print("Done. Saved in:", OUT_DIR)
    print(" - Fig_ROMDrop_Overlay_Fair.png")
    print(" - Fig_ROMDrop_FixedRep_Paired.png")
    print(" - Fig_ROMDrop_FixedRep_Values.csv")


if __name__ == "__main__":
    main()
