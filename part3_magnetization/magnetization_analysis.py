"""
Superconductivity Lab (Part III) — Data Analysis & Plotting Script
==================================================================
Analyzes PhysDAQ CSV acquisitions of differential pickup-coil measurements
for Type I (Pb) and Type II superconducting cores across six temperature
setpoints (fine and coarse He-4 vapor-pressure manometers).

Outputs:
    1. Console summary table of H_c1 (Type II) and H_c up/down/average (Type I)
       for all six runs -> Table II of the report.
    2. magnetization_check_22K_fine.png and full_experiment_summary.png:
       diagnostic figures (not used in the final report).
    3. A fine-gauge-only parabolic fit and coarse-gauge offset estimate
       (an earlier analysis step; the report's final Pb fit fixes T_c instead).

Dependencies:
    pip install numpy pandas matplotlib
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =====================================================================
# Configuration Constants
# =====================================================================
# Folder containing the PhysDAQ *_acquisition_only_data.csv files.
# Update this path if your CSV files are stored in a subfolder.
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "part3_magnetization_raw"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# Electromagnet current-to-field conversion: 10 mA = 6 Gauss -> 600 Gauss/A
COIL_CAL_GAUSS_PER_AMP = 600.0

# Current threshold [A] used to identify zero-field baseline points for DC offset removal
ZERO_CURRENT_THRESHOLD_A = 0.002

# Signal amplitude thresholds used during automatic critical-field extraction
MIN_SIGNAL_MV_S = 0.1      # Minimum integrated signal [mV*s] to consider sample superconducting
TYPE1_HIGH_FIELD_G = 700.0 # Field [G] above which Type I (Pb) is safely in the normal state
TYPE1_DN_PEAK_MIN_G = 450.0
TYPE1_DN_PEAK_MAX_G = 640.0

# Standard He-4 saturated vapor pressure reference curve (ITS-90)
HE4_ITS90_T_K = np.array([2.00, 2.12, 2.20, 2.30, 2.40, 2.50, 2.60, 2.68, 2.80, 2.90, 3.00])
HE4_ITS90_P_TORR = np.array([23.8, 33.1, 40.1, 50.4, 62.6, 76.6, 92.6, 107.0, 131.6, 155.1, 182.1])

# Output figure filenames (matching the placeholders in superconductivity_lab_report.tex)
PAIR_FIG_OUTPUT = OUTPUT_DIR / "magnetization_check_22K_fine.png"
SUMMARY_FIG_OUTPUT = OUTPUT_DIR / "full_experiment_summary.png"

# Full dataset definition:
# (label, t_type2, t_type1, file_type2, file_type1, T_nominal_K, gauge_category)
ALL_PAIRS: List[Tuple[str, str, str, str, str, float, str]] = [
    (
        "1 (2.12 K - Fine)",
        "16:48:53",
        "16:52:25",
        "experiment 09_12_2026_16_48_53_acquisition_only_data.csv",
        "experiment 09_12_2026_16_52_25_acquisition_only_data.csv",
        2.12,
        "Fine",
    ),
    (
        "2 (2.20 K - Fine)",
        "16:55:12",
        "16:57:36",
        "experiment 09_12_2026_16_55_12_acquisition_only_data.csv",
        "experiment 09_12_2026_16_57_36_acquisition_only_data.csv",
        2.20,
        "Fine",
    ),
    (
        "3 (2.30 K - Fine)",
        "17:00:27",
        "17:02:51",
        "experiment 09_12_2026_17_00_27_acquisition_only_data.csv",
        "experiment 09_12_2026_17_02_51_acquisition_only_data.csv",
        2.30,
        "Fine",
    ),
    (
        "4 (2.20 K - Coarse)",
        "17:07:03",
        "17:09:25",
        "experiment 09_12_2026_17_07_03_acquisition_only_data.csv",
        "experiment 09_12_2026_17_09_25_acquisition_only_data.csv",
        2.20,
        "Coarse",
    ),
    (
        "5 (2.40 K - Coarse)",
        "17:12:54",
        "17:15:42",
        "experiment 09_12_2026_17_12_54_acquisition_only_data.csv",
        "experiment 09_12_2026_17_15_42_acquisition_only_data.csv",
        2.40,
        "Coarse",
    ),
    (
        "6 (2.60 K - Coarse/Dry)",
        "17:18:35",
        "17:20:57",
        "experiment 09_12_2026_17_18_35_acquisition_only_data.csv",
        "experiment 09_12_2026_17_20_57_acquisition_only_data.csv",
        2.60,
        "Coarse (Dry)",
    ),
]


# =====================================================================
# Data Loading and Numerical Integration
# =====================================================================
def load_and_integrate_curve(
    filepath: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Load a single PhysDAQ CSV file, align coil current and induced pickup
    voltage timestamps, remove the zero-field DC voltage offset, and compute
    the cumulative trapezoidal integral proportional to magnetization M(H).

    Args:
        filepath: Path to the PhysDAQ *_acquisition_only_data.csv file.

    Returns:
        t_v: Time vector for voltage samples [s].
        H_gauss: Magnetic field aligned to voltage timestamps [Gauss].
        V_mV: Differential induced pickup voltage [mV].
        M_proxy_mV_s: -integral((V - V_0) dt) [mV*s], proportional to -M(H).
        v_offset_uV: Estimated zero-field DC offset voltage [uV].
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)

    required_cols = [
        "sample_device",
        "b1/multimeter2.sample_elapsed_s",
        "b1/multimeter2.voltage_dc",
        "b1/multimeter.sample_elapsed_s",
        "b1/multimeter.current_dc",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing expected columns in {filepath.name}: {missing_cols}")

    # Separate asynchronous completion rows by device:
    #   b1/multimeter  -> DC magnet current (I)
    #   b1/multimeter2 -> Differential pickup coil voltage (V_ind)
    df_v = (
        df[df["sample_device"] == "b1/multimeter2"][
            ["b1/multimeter2.sample_elapsed_s", "b1/multimeter2.voltage_dc"]
        ]
        .dropna()
        .sort_values("b1/multimeter2.sample_elapsed_s")
        .reset_index(drop=True)
    )
    df_i = (
        df[df["sample_device"] == "b1/multimeter"][
            ["b1/multimeter.sample_elapsed_s", "b1/multimeter.current_dc"]
        ]
        .dropna()
        .sort_values("b1/multimeter.sample_elapsed_s")
        .reset_index(drop=True)
    )

    if df_v.empty or df_i.empty:
        raise ValueError(f"Insufficient multimeter samples in {filepath.name}")

    t_v = df_v["b1/multimeter2.sample_elapsed_s"].to_numpy(dtype=float)
    v = df_v["b1/multimeter2.voltage_dc"].to_numpy(dtype=float)

    t_i = df_i["b1/multimeter.sample_elapsed_s"].to_numpy(dtype=float)
    curr = df_i["b1/multimeter.current_dc"].to_numpy(dtype=float)

    # Interpolate coil current onto the exact voltage measurement timestamps
    curr_interp = np.interp(t_v, t_i, curr)
    H_gauss = curr_interp * COIL_CAL_GAUSS_PER_AMP

    # Estimate DC voltage offset from samples taken when magnet current is ~0 A
    baseline_mask = np.abs(curr_interp) < ZERO_CURRENT_THRESHOLD_A
    v_offset = float(np.mean(v[baseline_mask])) if np.any(baseline_mask) else 0.0

    # Cumulative trapezoidal integration: integral_{0}^{t} (V(t') - V_0) dt'
    v_corr = v - v_offset
    dt = np.diff(t_v)
    int_v_corr = np.zeros_like(v_corr, dtype=float)
    int_v_corr[1:] = np.cumsum(0.5 * (v_corr[1:] + v_corr[:-1]) * dt)

    # Negate the integral because V_ind ~ +dB/dt -> -integral(V dt) tracks diamagnetic -M
    return t_v, H_gauss, v * 1000.0, -int_v_corr * 1000.0, v_offset * 1e6


def find_midpoint_crossing(
    h_vals: np.ndarray,
    m_vals: np.ndarray,
    target_m: float,
    scan_direction: str,
) -> float:
    """
    Locate the magnetic field H where the magnetization proxy crosses target_m
    using linear interpolation along the steep transition edge.

    Args:
        h_vals: Magnetic field array [Gauss].
        m_vals: Magnetization proxy array [mV*s].
        target_m: Midpoint level between peak and normal-state baseline [mV*s].
        scan_direction:
            'forward_falling'  -> Sweep UP after peak (m drops across target_m)
            'backward_rising'  -> Sweep DOWN before peak (scan back from peak to high H)

    Returns:
        Interpolated critical field H_c [Gauss], or np.nan if no crossing exists.
    """
    n = len(m_vals)
    if n < 2:
        return np.nan

    if scan_direction == "forward_falling":
        for k in range(n - 1):
            if m_vals[k] >= target_m and m_vals[k + 1] < target_m:
                dm = m_vals[k + 1] - m_vals[k]
                if dm == 0.0:
                    return float(h_vals[k])
                frac = (target_m - m_vals[k]) / dm
                return float(h_vals[k] + frac * (h_vals[k + 1] - h_vals[k]))
    elif scan_direction == "backward_rising":
        for k in range(n - 1, 0, -1):
            if m_vals[k] >= target_m and m_vals[k - 1] < target_m:
                dm = m_vals[k] - m_vals[k - 1]
                if dm == 0.0:
                    return float(h_vals[k])
                frac = (target_m - m_vals[k - 1]) / dm
                return float(h_vals[k - 1] + frac * (h_vals[k] - h_vals[k - 1]))
    else:
        raise ValueError(f"Unsupported scan_direction: {scan_direction}")

    return np.nan


# =====================================================================
# Critical Field Extraction
# =====================================================================
def extract_pair_metrics(
    pair_entry: Tuple[str, str, str, str, str, float, str],
) -> Optional[Dict[str, object]]:
    """
    Extract H_c1 (Type II sweep up) and H_c (Type I sweep up, down, average)
    plus the ratio H_c1 / H_c for one temperature setpoint pair.
    """
    label, t2_str, t1_str, f_t2, f_t1, t_nom, gauge = pair_entry
    path_t2 = DATA_DIR / f_t2
    path_t1 = DATA_DIR / f_t1

    try:
        _, H2, _, M2, _ = load_and_integrate_curve(path_t2)
        _, H1, _, M1, _ = load_and_integrate_curve(path_t1)
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
        print(f"[SKIP] {label}: {exc}")
        return None

    # --- Type II: lower critical field H_c1 at the peak of -M(H) on sweep UP ---
    idx_max2 = int(np.argmax(H2))
    up_H2, up_M2 = H2[: idx_max2 + 1], M2[: idx_max2 + 1]
    hc1_up = float(up_H2[np.argmax(up_M2)]) if np.max(up_M2) > MIN_SIGNAL_MV_S else np.nan

    # --- Type I (Pb): split into sweep UP and sweep DOWN at maximum field ---
    idx_max1 = int(np.argmax(H1))
    up_H1, up_M1 = H1[: idx_max1 + 1], M1[: idx_max1 + 1]
    dn_H1, dn_M1 = H1[idx_max1:], M1[idx_max1:]

    # Type I Sweep UP midpoint transition
    high_mask_up = up_H1 > TYPE1_HIGH_FIELD_G
    if np.any(high_mask_up) and np.max(up_M1) > MIN_SIGNAL_MV_S:
        base_up = float(np.mean(up_M1[high_mask_up]))
        peak_up = float(np.max(up_M1))
        mid_up = 0.5 * (peak_up + base_up)
        idx_pk_up = int(np.argmax(up_M1))
        hc_up = find_midpoint_crossing(
            up_H1[idx_pk_up:], up_M1[idx_pk_up:], mid_up, scan_direction="forward_falling"
        )
    else:
        hc_up = np.nan

    # Type I Sweep DOWN midpoint transition
    high_mask_dn = dn_H1 > TYPE1_HIGH_FIELD_G
    mid_mask_dn = (dn_H1 > TYPE1_DN_PEAK_MIN_G) & (dn_H1 < TYPE1_DN_PEAK_MAX_G)
    if (
        np.any(high_mask_dn)
        and np.any(mid_mask_dn)
        and (np.max(dn_M1[mid_mask_dn]) - np.mean(dn_M1[high_mask_dn])) > MIN_SIGNAL_MV_S
    ):
        base_dn = float(np.mean(dn_M1[high_mask_dn]))
        peak_dn = float(np.max(dn_M1[mid_mask_dn]))
        mid_dn = 0.5 * (peak_dn + base_dn)
        pk_dn_idx = int(np.where(mid_mask_dn)[0][np.argmax(dn_M1[mid_mask_dn])])
        hc_dn = find_midpoint_crossing(
            dn_H1[: pk_dn_idx + 1], dn_M1[: pk_dn_idx + 1], mid_dn, scan_direction="backward_rising"
        )
    else:
        hc_dn = np.nan

    # Average Type I critical field across sweep directions
    if np.isnan(hc_up) and np.isnan(hc_dn):
        hc_avg = np.nan
    else:
        hc_avg = float(np.nanmean([hc_up, hc_dn]))

    ratio = (
        float(hc1_up / hc_avg)
        if (not np.isnan(hc1_up) and not np.isnan(hc_avg) and hc_avg != 0.0)
        else np.nan
    )

    return {
        "label": label,
        "t2": t2_str,
        "t1": t1_str,
        "T_nom": t_nom,
        "gauge": gauge,
        "Hc1_II": hc1_up,
        "Hc_I_up": hc_up,
        "Hc_I_dn": hc_dn,
        "Hc_I_avg": hc_avg,
        "ratio": ratio,
    }


# =====================================================================
# Parabolic Law Fitting and Coarse-Gauge Calibration
# =====================================================================
def fit_parabolic_law(t_vals: np.ndarray, hc_vals: np.ndarray) -> Dict[str, float]:
    """
    Fit Type I critical field data to the empirical parabolic law:
        H_c(T) = H_c0 * (1 - (T / T_c)^2) = a + b * T^2

    Returns slope/intercept, physical parameters (Hc0, Tc), and propagated
    1-sigma uncertainties when at least 3 data points are available.
    """
    t2 = np.asarray(t_vals, dtype=float) ** 2
    hc = np.asarray(hc_vals, dtype=float)

    if len(t2) < 2:
        raise ValueError("At least 2 fine-gauge data points are required for a linear fit.")

    if len(t2) >= 3:
        coeffs, cov = np.polyfit(t2, hc, 1, cov=True)
        b_slope, a_intercept = float(coeffs[0]), float(coeffs[1])
    else:
        coeffs = np.polyfit(t2, hc, 1)
        b_slope, a_intercept = float(coeffs[0]), float(coeffs[1])
        cov = None

    if a_intercept <= 0.0 or b_slope >= 0.0:
        raise ValueError(
            f"Unphysical parabolic fit coefficients: a={a_intercept:.2f}, b={b_slope:.2f}"
        )

    hc0 = a_intercept
    tc = float(np.sqrt(-a_intercept / b_slope))

    # Standard error propagation using the full parameter covariance matrix [b, a]
    if cov is not None and np.all(np.isfinite(cov)):
        hc0_err = float(np.sqrt(max(cov[1, 1], 0.0)))
        d_tc_db = a_intercept / (2.0 * (b_slope**2) * tc)
        d_tc_da = -1.0 / (2.0 * b_slope * tc)
        grad = np.array([d_tc_db, d_tc_da], dtype=float)
        tc_var = float(grad @ cov @ grad)
        tc_err = float(np.sqrt(max(tc_var, 0.0)))
    else:
        hc0_err = np.nan
        tc_err = np.nan

    return {
        "a": a_intercept,
        "b": b_slope,
        "Hc0": hc0,
        "Hc0_err": hc0_err,
        "Tc": tc,
        "Tc_err": tc_err,
    }


def infer_calibrated_temperature(hc_val: float, fit_params: Dict[str, float]) -> float:
    """Invert H_c(T) = a + b * T^2 to estimate the true bath temperature T [K]."""
    t2_est = (hc_val - fit_params["a"]) / fit_params["b"]
    if t2_est < 0.0:
        return np.nan
    return float(np.sqrt(t2_est))


# =====================================================================
# Visualization Functions
# =====================================================================
def plot_pair_diagnostics(
    file_type2: Path,
    file_type1: Path,
    title_t2: str,
    title_t1: str,
    output_path: Path,
) -> bool:
    """
    Create the 2x3 diagnostic figure showing H(t), induced voltage V_ind(t),
    and integrated magnetization proxy (-integral(V - V0) dt) vs H for both
    Type II and Type I cores at one temperature setpoint (Figure 5 in report).
    """
    try:
        t2, H2, V2, M2, off2 = load_and_integrate_curve(file_type2)
        t1, H1, V1, M1, off1 = load_and_integrate_curve(file_type1)
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
        print(f"[SKIP PLOT] Could not generate {output_path.name}: {exc}")
        return False

    print(
        f"{title_t2}: max H = {H2.max():.1f} G, "
        f"V_min = {V2.min() * 1000:.2f} uV, V_max = {V2.max() * 1000:.2f} uV, "
        f"V_offset = {off2:.2f} uV"
    )
    print(
        f"{title_t1}: max H = {H1.max():.1f} G, "
        f"V_min = {V1.min() * 1000:.2f} uV, V_max = {V1.max() * 1000:.2f} uV, "
        f"V_offset = {off1:.2f} uV"
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # --- Top row: Type II core ---
    idx_max2 = int(np.argmax(H2))
    axes[0, 0].plot(t2, H2, "k-")
    axes[0, 0].set_title(f"{title_t2}: H(t)")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("H [Gauss]")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t2, V2, "g-")
    axes[0, 1].set_title(f"{title_t2}: Induced V(t)")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("V_ind [mV]")
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(H2[: idx_max2 + 1], M2[: idx_max2 + 1], "b.-", label="Sweep Up")
    axes[0, 2].plot(H2[idx_max2:], M2[idx_max2:], "r.-", label="Sweep Down")
    axes[0, 2].set_title(f"{title_t2}: -∫V dt vs H")
    axes[0, 2].set_xlabel("H [Gauss]")
    axes[0, 2].set_ylabel("-∫(V - V0) dt [mV·s]")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # --- Bottom row: Type I (Pb) core ---
    idx_max1 = int(np.argmax(H1))
    axes[1, 0].plot(t1, H1, "k-")
    axes[1, 0].set_title(f"{title_t1}: H(t)")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("H [Gauss]")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t1, V1, "g-")
    axes[1, 1].set_title(f"{title_t1}: Induced V(t)")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("V_ind [mV]")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(H1[: idx_max1 + 1], M1[: idx_max1 + 1], "b.-", label="Sweep Up")
    axes[1, 2].plot(H1[idx_max1:], M1[idx_max1:], "r.-", label="Sweep Down")
    axes[1, 2].set_title(f"{title_t1}: -∫V dt vs H")
    axes[1, 2].set_xlabel("H [Gauss]")
    axes[1, 2].set_ylabel("-∫(V - V0) dt [mV·s]")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
    return True


def plot_summary_comparison(
    summary_df: pd.DataFrame,
    fit_params: Dict[str, float],
    output_path: Path,
) -> bool:
    """
    Create the 1x2 comparison figure of Type I (Pb) H_c vs T^2 before and after
    correcting the coarse-manometer zero-point offset (Figure 6 in report).
    """
    fine_df = summary_df[(summary_df["gauge"] == "Fine") & summary_df["Hc_I_avg"].notna()]
    coarse_df = summary_df[(summary_df["gauge"] == "Coarse") & summary_df["Hc_I_avg"].notna()]

    if fine_df.empty:
        print(f"[SKIP PLOT] No valid fine-gauge rows for {output_path.name}")
        return False

    t_fine = fine_df["T_nom"].to_numpy(dtype=float)
    hc_fine = fine_df["Hc_I_avg"].to_numpy(dtype=float)

    t_coarse_nom = coarse_df["T_nom"].to_numpy(dtype=float)
    hc_coarse = coarse_df["Hc_I_avg"].to_numpy(dtype=float)
    t_coarse_cal = np.array(
        [infer_calibrated_temperature(hc, fit_params) for hc in hc_coarse], dtype=float
    )

    # Determine x-axis range dynamically while keeping [4, 9] K^2 as baseline span
    all_t2 = np.concatenate([t_fine**2, t_coarse_nom**2, t_coarse_cal[np.isfinite(t_coarse_cal)] ** 2])
    t2_min = min(4.0, float(np.min(all_t2)) - 0.3)
    t2_max = max(9.0, float(np.max(all_t2)) + 0.3)
    t2_grid = np.linspace(t2_min, t2_max, 120)
    hc_fit_line = fit_params["a"] + fit_params["b"] * t2_grid

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: uncorrected coarse-gauge readings
    ax1.scatter(t_fine**2, hc_fine, color="blue", s=70, label="Fine gauge (2.12, 2.20, 2.30 K)")
    if len(hc_coarse) > 0:
        ax1.scatter(
            t_coarse_nom**2,
            hc_coarse,
            color="red",
            marker="s",
            s=70,
            label="Coarse gauge (uncorrected 2.20, 2.40 K)",
        )
    ax1.plot(t2_grid, hc_fit_line, "b--", alpha=0.6, label="Fine-gauge parabolic law")
    ax1.set_title("Type I $H_c$ vs $T^2$ (Uncorrected Coarse Gauge)")
    ax1.set_xlabel("$T^2$ [$K^2$]")
    ax1.set_ylabel("$H_c$ [Gauss]")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right panel: after coarse-gauge offset calibration
    ax2.scatter(t_fine**2, hc_fine, color="blue", s=70, label="Fine gauge (2.12, 2.20, 2.30 K)")
    valid_cal = np.isfinite(t_coarse_cal)
    if np.any(valid_cal):
        cal_labels = ", ".join(f"{val:.2f}" for val in t_coarse_cal[valid_cal])
        ax2.scatter(
            t_coarse_cal[valid_cal] ** 2,
            hc_coarse[valid_cal],
            color="green",
            marker="D",
            s=70,
            label=f"Coarse gauge (calibrated: {cal_labels} K)",
        )
    ax2.plot(
        t2_grid,
        hc_fit_line,
        "k--",
        alpha=0.6,
        label=rf"Unified curve: $T_c \approx {fit_params['Tc']:.2f}$ K",
    )
    ax2.set_title("Type I $H_c$ vs $T^2$ (After Gauge Offset Calibration)")
    ax2.set_xlabel("$T^2$ [$K^2$]")
    ax2.set_ylabel("$H_c$ [Gauss]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
    return True


# =====================================================================
# Main Analysis Pipeline
# =====================================================================
def main() -> None:
    """Run full data analysis, print summary tables, and export both figures."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Diagnostic plots for the 2.20 K fine-gauge pair (Run 2 -> Figure 5)
    print("--- Step 1: Generating 2.20 K (Fine Gauge) Diagnostic Figure ---")
    run2 = ALL_PAIRS[1]
    plot_pair_diagnostics(
        file_type2=DATA_DIR / run2[3],
        file_type1=DATA_DIR / run2[4],
        title_t2="File 12 (16:55:12)",
        title_t1="File 36 (16:57:36)",
        output_path=PAIR_FIG_OUTPUT,
    )

    # 2) Extract critical fields across all six experimental pairs
    print("\n--- Step 2: Extracting Critical Fields for All 6 Runs ---")
    rows: List[Dict[str, object]] = []
    for pair_entry in ALL_PAIRS:
        metrics = extract_pair_metrics(pair_entry)
        if metrics is not None:
            rows.append(metrics)

    if not rows:
        print("No CSV datasets were loaded. Check DATA_DIR and CSV filenames.")
        return

    summary_df = pd.DataFrame(rows)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))

    # 3) Fit parabolic law on the calibrated fine-gauge Type I points
    fine_df = summary_df[(summary_df["gauge"] == "Fine") & summary_df["Hc_I_avg"].notna()]
    if len(fine_df) < 2:
        print("\n[WARN] Fewer than 2 valid fine-gauge points available; skipping fit.")
        return

    print("\n--- Step 3: Parabolic Law Fit (Fine Gauge, Type I Pb) ---")
    try:
        fit_params = fit_parabolic_law(
            fine_df["T_nom"].to_numpy(dtype=float),
            fine_df["Hc_I_avg"].to_numpy(dtype=float),
        )
    except ValueError as exc:
        print(f"[ERROR] Fit failed: {exc}")
        return

    print(
        f"Hc(T) = {fit_params['a']:.1f} - {-fit_params['b']:.2f} * T^2\n"
        f"  Hc0 = {fit_params['Hc0']:.1f} +/- {fit_params['Hc0_err']:.1f} G\n"
        f"  Tc  = {fit_params['Tc']:.2f} +/- {fit_params['Tc_err']:.2f} K"
    )

    # 4) Cross-calibrate coarse-gauge points using the fine-gauge curve & ITS-90
    print("\n--- Step 4: Coarse-Gauge Temperature & Pressure Offset Calibration ---")
    coarse_df = summary_df[(summary_df["gauge"] == "Coarse") & summary_df["Hc_I_avg"].notna()]
    for _, row in coarse_df.iterrows():
        hc_val = float(row["Hc_I_avg"])
        t_nom = float(row["T_nom"])
        t_true = infer_calibrated_temperature(hc_val, fit_params)
        if np.isnan(t_true):
            print(f"{row['label']}: Hc = {hc_val:.1f} G -> Could not invert temperature.")
            continue

        p_read = float(np.interp(t_nom, HE4_ITS90_T_K, HE4_ITS90_P_TORR))
        p_true = float(np.interp(t_true, HE4_ITS90_T_K, HE4_ITS90_P_TORR))
        print(
            f"{row['label']}: Hc_I_avg = {hc_val:.1f} G -> "
            f"T_true = {t_true:.2f} K (reported {t_nom:.2f} K, offset = +{t_true - t_nom:.2f} K) | "
            f"P_read = {p_read:.1f} Torr, P_true = {p_true:.1f} Torr "
            f"(Delta P = +{p_true - p_read:.1f} Torr)"
        )

    # 5) Export summary comparison figure (Figure 6 in the LaTeX report)
    print("\n--- Step 5: Generating Summary Fit Figure ---")
    plot_summary_comparison(summary_df, fit_params, SUMMARY_FIG_OUTPUT)


if __name__ == "__main__":
    main()