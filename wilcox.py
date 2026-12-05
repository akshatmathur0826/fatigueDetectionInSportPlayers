# results_rom_plot_and_wilcoxon.py
# Run: python results_rom_plot_and_wilcoxon.py
#
# Requirements:
#   pip install pandas openpyxl matplotlib numpy scipy
#
# Outputs (in analysis_out/):
#   - Fig_ROMDrop_Overlay_Fair.png
#   - ROMDrop_PairedPerParticipant.csv
#   - ROMDrop_Wilcoxon_Result.csv

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon


# ----------------------------- CONFIG -----------------------------
TRIAL_CONDITION = {1: "No-Feedback", 2: "Feedback", 3: "No-Feedback", 4: "Feedback"}

OUT_DIR = "analysis_out"
os.makedirs(OUT_DIR, exist_ok=True)

# Baseline stabilization: use median baseline over first N post-baseline reps (more stable)
BASE_STABLE_REPS = 3

# Wilcoxon uses mean ROM drop over reps 1..K_common (post-baseline), where:
# K_common = min(K_TARGET, max reps in No-Feedback, max reps in Feedback) per participant
K_TARGET = 10

# Require at least this many reps to compute a participant’s mean (prevents nonsense from tiny samples)
MIN_REPS_FOR_STATS = 6

# Main figure filename
FIG_OUT = os.path.join(OUT_DIR, "Fig_ROMDrop_Overlay_Fair.png")

# ----------------------------- INPUT: UPDATE THIS -----------------------------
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
    "P06": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Zack/shoulder_metrics_20260114_195632.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Zack/shoulder_metrics_20260114_195922.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Zack/shoulder_metrics_20260114_200132.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Zack/shoulder_metrics_20260114_200319.xlsx",
    ],
    "P07": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Y/shoulder_metrics_20260113_181721.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Y/shoulder_metrics_20260113_182052.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Y/shoulder_metrics_20260113_182230.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Y/shoulder_metrics_20260113_182404.xlsx",
    ],
    "P08": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Min_reverse/shoulder_metrics_20260114_172417.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Min_reverse/shoulder_metrics_20260114_172631.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Min_reverse/shoulder_metrics_20260114_172759.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Min_reverse/shoulder_metrics_20260114_172909.xlsx",   
    ],
    "P09": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Kevin/shoulder_metrics_20260114_200920.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Kevin/shoulder_metrics_20260114_201130.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Kevin/shoulder_metrics_20260114_201305.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/Kevin/shoulder_metrics_20260114_201433.xlsx",   
    ],
    "P10": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/DU/shoulder_metrics_20260114_161735.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/DU/shoulder_metrics_20260114_162121.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/DU/shoulder_metrics_20260114_162427.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/DU/shoulder_metrics_20260114_162710.xlsx",   
    ],
    "P11": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/D/shoulder_metrics_20260113_180658.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/D/shoulder_metrics_20260113_180929.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/D/shoulder_metrics_20260113_181057.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/D/shoulder_metrics_20260113_181247.xlsx",   
    ],
    "P12": [
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194348.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194607.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_194826.xlsx",
        "/Users/akshatmathur/Desktop/Research Paper/OAK-D Pro/oak-template/logs/ciao/shoulder_metrics_20260114_195016.xlsx",   
    ],
    
}

# ----------------------------- COLUMN NAMES -----------------------------
REP_COLS = ["rep_count_shoulder_L", "rep_count_shoulder_R"]

# Shoulder baseline/current
SH_BASE = ["shoulder_baseline_rom_L", "shoulder_baseline_rom_R"]
SH_CUR  = ["shoulder_current_rom_L", "shoulder_current_rom_R"]

# Elbow baseline/current
EL_BASE = ["elbow_baseline_rom_L", "elbow_baseline_rom_R"]
EL_CUR  = ["elbow_current_rom_L", "elbow_current_rom_R"]


# ----------------------------- HELPERS -----------------------------
def load_trial(path: str) -> pd.DataFrame:
    df = pd.read_excel(path).copy()
    if "t_rel_s" not in df.columns:
        raise ValueError(f"{path}: missing 't_rel_s'")

    # numeric conversion (keep iso_time as string if present)
    for c in df.columns:
        if c == "iso_time":
            continue
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="ignore")

    # rep_abs from max(L,R)
    for c in REP_COLS:
        if c not in df.columns:
            raise ValueError(f"{path}: missing rep column {c}")
    df["rep_abs"] = df[REP_COLS].max(axis=1).astype(int)

    df = df.sort_values("t_rel_s").reset_index(drop=True)
    return df


def analysis_start_index(df: pd.DataFrame) -> int:
    """
    Start when baseline exists (after baseline capture reps).
    Marker: shoulder_baseline_rom_L becomes non-null.
    """
    col = "shoulder_baseline_rom_L"
    if col not in df.columns:
        raise ValueError("Expected 'shoulder_baseline_rom_L' not found.")
    mask = pd.to_numeric(df[col], errors="coerce").notna()
    if mask.any():
        return int(mask.idxmax())
    return 0


def build_rep_table_postbaseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per rep AFTER baseline exists.
    Uses last frame per rep_abs. Adds rep_rel starting at 1.
    """
    start_i = analysis_start_index(df)
    dfA = df.loc[start_i:].copy().sort_values("t_rel_s")

    dfR = dfA.groupby("rep_abs", as_index=False).last()
    if len(dfR) == 0:
        return dfR

    rep0 = int(dfR["rep_abs"].iloc[0])
    dfR["rep_rel"] = dfR["rep_abs"] - rep0 + 1

    # Ensure unique rep_rel
    dfR = dfR.drop_duplicates(subset=["rep_rel"], keep="last").sort_values("rep_rel").reset_index(drop=True)
    return dfR


def stable_baseline(dfR: pd.DataFrame, base_cols: List[str], n: int) -> float:
    """
    Stable baseline = median of baseline ROM values over first n post-baseline reps.
    Pools L+R and reps for robustness.
    """
    dfN = dfR[dfR["rep_rel"].between(1, n)]
    vals: List[float] = []
    for c in base_cols:
        if c in dfN.columns:
            v = pd.to_numeric(dfN[c], errors="coerce").to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            vals.extend(v.tolist())
    if not vals:
        return float("nan")
    return float(np.median(np.array(vals, dtype=float)))


def drop_pct(base: float, cur: float) -> float:
    """
    Drop% = 100*(base-cur)/base. Clamp improvements to 0.
    """
    if not np.isfinite(base) or base <= 1e-9:
        return float("nan")
    if not np.isfinite(cur):
        return float("nan")
    d = (base - cur) / base * 100.0
    return float(max(0.0, d))


def combined_rom_drop_curve(dfR: pd.DataFrame) -> pd.Series:
    """
    Combined ROM drop per rep_rel using shoulder+elbow (L+R).
    Baseline stabilized using first BASE_STABLE_REPS post-baseline reps.
    """
    if len(dfR) == 0:
        return pd.Series(dtype=float)

    sh_b = stable_baseline(dfR, SH_BASE, BASE_STABLE_REPS)
    el_b = stable_baseline(dfR, EL_BASE, BASE_STABLE_REPS)

    drops = []
    idx = dfR["rep_rel"].astype(int).to_numpy()

    for _, row in dfR.iterrows():
        vals = []

        # shoulder L/R
        for c in SH_CUR:
            cur = float(pd.to_numeric(pd.Series([row.get(c, np.nan)]), errors="coerce").iloc[0])
            vals.append(drop_pct(sh_b, cur))

        # elbow L/R
        for c in EL_CUR:
            cur = float(pd.to_numeric(pd.Series([row.get(c, np.nan)]), errors="coerce").iloc[0])
            vals.append(drop_pct(el_b, cur))

        v = np.array(vals, dtype=float)
        v = v[np.isfinite(v)]
        drops.append(float(np.mean(v)) if v.size else float("nan"))

    s = pd.Series(drops, index=idx).sort_index()
    s = s[~s.index.duplicated(keep="last")]  # safety
    return s


def aggregate_median_iqr(curves: List[pd.Series]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns reps, median, q25, q75 (true IQR band).
    """
    if not curves:
        return np.array([]), np.array([]), np.array([]), np.array([])

    cleaned = [s.sort_index()[~s.index.duplicated(keep="last")] for s in curves]
    dfW = pd.concat(cleaned, axis=1).sort_index()

    reps = dfW.index.to_numpy(dtype=int)
    med = dfW.median(axis=1, skipna=True).to_numpy(dtype=float)
    q25 = dfW.quantile(0.25, axis=1, interpolation="linear").to_numpy(dtype=float)
    q75 = dfW.quantile(0.75, axis=1, interpolation="linear").to_numpy(dtype=float)
    return reps, med, q25, q75


def max_rep(curves: List[pd.Series]) -> int:
    m = 0
    for s in curves:
        if s is None or len(s) == 0:
            continue
        m = max(m, int(np.nanmax(s.index.to_numpy(dtype=int))))
    return m


def plot_overlay_fair(no_curves: List[pd.Series], fb_curves: List[pd.Series], outpath: str):
    """
    Fair overlay: x-range = 1..min(max_no, max_fb)
    """
    reps_no, med_no, q25_no, q75_no = aggregate_median_iqr(no_curves)
    reps_fb, med_fb, q25_fb, q75_fb = aggregate_median_iqr(fb_curves)

    if reps_no.size == 0 or reps_fb.size == 0:
        raise RuntimeError("Need both No-Feedback and Feedback curves to plot overlay.")

    xmax = min(max_rep(no_curves), max_rep(fb_curves))
    x = np.arange(1, xmax + 1, dtype=int)

    def reindex_to_x(reps, arr):
        return pd.Series(arr, index=reps).reindex(x).to_numpy(dtype=float)

    med_no_x = np.maximum(0.0, reindex_to_x(reps_no, med_no))
    q25_no_x = np.maximum(0.0, reindex_to_x(reps_no, q25_no))
    q75_no_x = np.maximum(0.0, reindex_to_x(reps_no, q75_no))

    med_fb_x = np.maximum(0.0, reindex_to_x(reps_fb, med_fb))
    q25_fb_x = np.maximum(0.0, reindex_to_x(reps_fb, q25_fb))
    q75_fb_x = np.maximum(0.0, reindex_to_x(reps_fb, q75_fb))

    plt.figure(figsize=(8, 5.5))
    plt.plot(x, med_no_x, label="No-Feedback")
    plt.fill_between(x, q25_no_x, q75_no_x, alpha=0.2)

    plt.plot(x, med_fb_x, label="Feedback")
    plt.fill_between(x, q25_fb_x, q75_fb_x, alpha=0.2)

    plt.title("ROM Drop vs Repetitions (Post-Baseline)")
    plt.xlabel("Repetition (post-baseline)")
    plt.ylabel("ROM drop (%)")

    ymax = np.nanmax([q75_no_x, q75_fb_x])
    if np.isfinite(ymax) and ymax > 0:
        plt.ylim(0, ymax * 1.05)
    else:
        plt.ylim(0, 1)

    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def mean_over_1_to_K(s: pd.Series, K: int, min_count: int) -> float:
    """
    Mean over reps 1..K, ignoring NaNs, requiring at least min_count values.
    """
    y = s.reindex(range(1, K + 1)).to_numpy(dtype=float)
    y = y[np.isfinite(y)]
    if y.size < min_count:
        return float("nan")
    return float(np.mean(y))


# ----------------------------- MAIN -----------------------------
def main():
    if not PARTICIPANTS:
        raise RuntimeError("Fill PARTICIPANTS with your 16 participants (each 4 trials).")

    # Collect per-trial curves for plotting
    curves_no: List[pd.Series] = []
    curves_fb: List[pd.Series] = []

    # Store per participant per condition trial curves to average (2 trials each)
    trial_curves_by_pid_cond: Dict[Tuple[str, str], List[pd.Series]] = {}

    # --- Load + compute curves ---
    for pid, paths in PARTICIPANTS.items():
        if len(paths) != 4:
            raise ValueError(f"{pid} must have exactly 4 log files (trials 1..4).")

        for trial_idx, path in enumerate(paths, start=1):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing file: {path}")

            df = load_trial(path)
            dfR = build_rep_table_postbaseline(df)
            s = combined_rom_drop_curve(dfR)

            cond = TRIAL_CONDITION[trial_idx]
            trial_curves_by_pid_cond.setdefault((pid, cond), []).append(s)

            if cond == "No-Feedback":
                curves_no.append(s)
            else:
                curves_fb.append(s)

    # --- Figure (your main result graph) ---
    plot_overlay_fair(curves_no, curves_fb, FIG_OUT)

    # --- Build per-participant MEAN curves (average of the 2 trials per condition) ---
    participant_mean_curve: Dict[Tuple[str, str], pd.Series] = {}
    for pid in sorted(PARTICIPANTS.keys()):
        for cond in ["No-Feedback", "Feedback"]:
            trials = trial_curves_by_pid_cond.get((pid, cond), [])
            if not trials:
                continue
            clean = [t.sort_index()[~t.index.duplicated(keep="last")] for t in trials]
            dfW = pd.concat(clean, axis=1).sort_index()
            participant_mean_curve[(pid, cond)] = dfW.mean(axis=1, skipna=True).sort_index()

    # --- Paired metric per participant + Wilcoxon ---
    rows = []
    no_vals, fb_vals, diffs = [], [], []

    for pid in sorted(PARTICIPANTS.keys()):
        s_no = participant_mean_curve.get((pid, "No-Feedback"))
        s_fb = participant_mean_curve.get((pid, "Feedback"))

        if s_no is None or s_fb is None or len(s_no) == 0 or len(s_fb) == 0:
            rows.append({"participant": pid, "K_common": np.nan, "No-Feedback": np.nan, "Feedback": np.nan, "diff_no_minus_fb": np.nan})
            continue

        max_no = int(np.nanmax(s_no.index))
        max_fb = int(np.nanmax(s_fb.index))
        K_common = min(K_TARGET, max_no, max_fb)

        m_no = mean_over_1_to_K(s_no, K_common, MIN_REPS_FOR_STATS)
        m_fb = mean_over_1_to_K(s_fb, K_common, MIN_REPS_FOR_STATS)
        diff = m_no - m_fb  # positive => feedback reduced drop (good)

        rows.append({"participant": pid, "K_common": K_common, "No-Feedback": m_no, "Feedback": m_fb, "diff_no_minus_fb": diff})

        if np.isfinite(m_no) and np.isfinite(m_fb):
            no_vals.append(m_no)
            fb_vals.append(m_fb)
            diffs.append(diff)

    df_pair = pd.DataFrame(rows)
    df_pair.to_csv(os.path.join(OUT_DIR, "ROMDrop_PairedPerParticipant.csv"), index=False)

    no_vals = np.array(no_vals, dtype=float)
    fb_vals = np.array(fb_vals, dtype=float)
    diffs = np.array(diffs, dtype=float)

    result = {
        "n_pairs": int(diffs.size),
        "W": np.nan,
        "p_two_sided": np.nan,
        "median_no": np.nan,
        "q1_no": np.nan,
        "q3_no": np.nan,
        "median_fb": np.nan,
        "q1_fb": np.nan,
        "q3_fb": np.nan,
        "median_diff_no_minus_fb": np.nan,
    }

    if diffs.size >= 5:
        W, p = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        result.update(
            {
                "W": float(W),
                "p_two_sided": float(p),
                "median_no": float(np.median(no_vals)),
                "q1_no": float(np.percentile(no_vals, 25)),
                "q3_no": float(np.percentile(no_vals, 75)),
                "median_fb": float(np.median(fb_vals)),
                "q1_fb": float(np.percentile(fb_vals, 25)),
                "q3_fb": float(np.percentile(fb_vals, 75)),
                "median_diff_no_minus_fb": float(np.median(diffs)),
            }
        )

    pd.DataFrame([result]).to_csv(os.path.join(OUT_DIR, "ROMDrop_Wilcoxon_Result.csv"), index=False)

    print("Done.")
    print("Figure:", FIG_OUT)
    print("Paired values CSV:", os.path.join(OUT_DIR, "ROMDrop_PairedPerParticipant.csv"))
    print("Wilcoxon result CSV:", os.path.join(OUT_DIR, "ROMDrop_Wilcoxon_Result.csv"))
    print("n_pairs =", result["n_pairs"], "p =", result["p_two_sided"])


if __name__ == "__main__":
    main()
