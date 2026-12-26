import os
import zipfile
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# Raw PhysDAQ data: one sub-folder per bath temperature (folder name = T in K).
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "part2_critical_field_raw")


def _frame(temp_k, raw):
    return pd.DataFrame({
        "Temperature_K": temp_k,
        "Sample_Device": raw["sample_device"],
        "Current_Elapsed_s": raw["b1/multimeter.sample_elapsed_s"],
        "Current_DC_A": raw["b1/multimeter.current_dc"],
        "Resistance_Elapsed_s": raw["b1/multimeter2.sample_elapsed_s"],
        "Resistance_4W_Ohm": raw["b1/multimeter2.resistance_4wire"],
    })


def load_measurements(source_path=DATA_DIR):
    """Load all temperature runs from the raw PhysDAQ folder, a ZIP of it, or compiled Excel."""
    if os.path.isdir(source_path):
        frames = []
        for folder in sorted(os.listdir(source_path), key=float):
            sub = os.path.join(source_path, folder)
            data_csv = [f for f in os.listdir(sub) if f.endswith("_data.csv")][0]
            frames.append(_frame(float(folder), pd.read_csv(os.path.join(sub, data_csv))))
        return pd.concat(frames, ignore_index=True)

    if source_path.endswith(".zip") and os.path.exists(source_path):
        frames = []
        with zipfile.ZipFile(source_path, "r") as z:
            data_files = sorted(
                [n for n in z.namelist() if n.endswith("_data.csv")],
                key=lambda x: float(x.split("/")[0]),
            )
            for fname in data_files:
                temp_k = float(fname.split("/")[0])
                with z.open(fname) as f:
                    raw = pd.read_csv(f)
                frames.append(
                    pd.DataFrame({
                        "Temperature_K": temp_k,
                        "Sample_Device": raw["sample_device"],
                        "Current_Elapsed_s": raw["b1/multimeter.sample_elapsed_s"],
                        "Current_DC_A": raw["b1/multimeter.current_dc"],
                        "Resistance_Elapsed_s": raw["b1/multimeter2.sample_elapsed_s"],
                        "Resistance_4W_Ohm": raw["b1/multimeter2.resistance_4wire"],
                    })
                )
        return pd.concat(frames, ignore_index=True)

    return pd.read_excel("measurements_by_temperature.xlsx", sheet_name="All_Measurements")


def get_aligned_sweeps(df_temp):
    """Interpolate I(t) onto fresh R(t) timestamps and split into up/down sweeps."""
    sub_I = (
        df_temp[df_temp["Sample_Device"] == "b1/multimeter"][
            ["Current_Elapsed_s", "Current_DC_A"]
        ]
        .dropna()
        .drop_duplicates(subset="Current_Elapsed_s")
        .sort_values("Current_Elapsed_s")
    )
    sub_R = (
        df_temp[df_temp["Sample_Device"] == "b1/multimeter2"][
            ["Resistance_Elapsed_s", "Resistance_4W_Ohm"]
        ]
        .dropna()
        .drop_duplicates(subset="Resistance_Elapsed_s")
        .sort_values("Resistance_Elapsed_s")
    )

    t_I, I_raw = sub_I["Current_Elapsed_s"].values, sub_I["Current_DC_A"].values
    t_R, R_raw = sub_R["Resistance_Elapsed_s"].values, sub_R["Resistance_4W_Ohm"].values

    valid = (t_R >= t_I.min()) & (t_R <= t_I.max())
    t_R, R_raw = t_R[valid], R_raw[valid]
    I_aligned = np.interp(t_R, t_I, I_raw)

    idx_max = int(np.argmax(I_aligned))
    sweep_up = pd.DataFrame({"t": t_R[:idx_max + 1], "I": I_aligned[:idx_max + 1], "R": R_raw[:idx_max + 1]})
    sweep_down = pd.DataFrame({"t": t_R[idx_max:], "I": I_aligned[idx_max:], "R": R_raw[idx_max:]})
    return sweep_up, sweep_down


def compute_endpoints(df_all):
    """Compute R_N (4.21 K), R_low (2.40 K, I<0.25 A), and R_plat (3.0-3.65 K)."""
    r_421 = df_all[
        (df_all["Temperature_K"] == 4.21) & (df_all["Sample_Device"] == "b1/multimeter2")
    ]["Resistance_4W_Ohm"].dropna()

    up_24, _ = get_aligned_sweeps(df_all[df_all["Temperature_K"] == 2.40])
    r_low_pts = up_24[up_24["I"] < 0.25]["R"]

    plat_values = []
    for t in [3.0, 3.1, 3.2, 3.3, 3.4, 3.45, 3.5, 3.55, 3.6, 3.65]:
        up, _ = get_aligned_sweeps(df_all[df_all["Temperature_K"] == t])
        dI_dt = np.gradient(up["I"].values, up["t"].values)
        ramp = up[dI_dt > 0.005].sort_values("I").drop_duplicates(subset="I")
        I_g = np.linspace(ramp["I"].min(), ramp["I"].max(), 500)
        R_sm = savgol_filter(np.interp(I_g, ramp["I"].values, ramp["R"].values), 21, 2)
        dR_dI = np.gradient(R_sm, I_g)
        mask = (R_sm >= 3.95) & (R_sm <= 4.65)
        if np.any(mask):
            idx = np.where(mask)[0]
            plat_values.append(R_sm[idx[np.argmin(np.abs(dR_dI[idx]))]])

    return {
        "R_N": (r_421.mean(), r_421.std(ddof=1), len(r_421)),
        "R_low": (r_low_pts.mean(), r_low_pts.std(ddof=1), len(r_low_pts)),
        "R_plat": (float(np.mean(plat_values)), float(np.std(plat_values, ddof=1)), len(plat_values)),
    }


def find_threshold_crossing(sweep_df, R_th, direction="up"):
    """Linear interpolation for exact crossing of R(I) = R_th."""
    I, R = sweep_df["I"].values, sweep_df["R"].values
    if direction == "down":
        I, R = I[::-1], R[::-1]

    if R[0] >= R_th or R.max() < R_th:
        return np.nan

    idx = int(np.where(R >= R_th)[0][0])
    if idx == 0:
        return float(I[0])

    I1, R1 = I[idx - 1], R[idx - 1]
    I2, R2 = I[idx], R[idx]
    return float(I1 + (R_th - R1) / (R2 - R1) * (I2 - I1)) if R2 != R1 else float(I2)


def fit_parabolic_law(T_arr, Ic_arr):
    """Linear fit I_c = a + b*T^2 with full covariance error propagation for I_0 and T_c."""
    x = np.asarray(T_arr, dtype=float) ** 2
    y = np.asarray(Ic_arr, dtype=float)
    (b, a), cov = np.polyfit(x, y, 1, cov=True)
    var_b, var_a, cov_ab = cov[0, 0], cov[1, 1], cov[0, 1]

    I0, sigma_I0 = a, np.sqrt(var_a)
    Tc = np.sqrt(-a / b)
    dTc_da = -1.0 / (2.0 * b * Tc)
    dTc_db = a / (2.0 * (b ** 2) * Tc)
    sigma_Tc = np.sqrt((dTc_da ** 2) * var_a + (dTc_db ** 2) * var_b + 2 * dTc_da * dTc_db * cov_ab)
    r2 = 1.0 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return I0, sigma_I0, Tc, sigma_Tc, r2


if __name__ == "__main__":
    df_all = load_measurements()
    temps = sorted(df_all["Temperature_K"].unique())
    ep = compute_endpoints(df_all)

    R_N = ep["R_N"][0]
    R_th_upper = 0.5 * (4.20 + R_N)  # 6.6753 Ohm
    R_th_total = 0.5 * (2.40 + R_N)  # 5.7753 Ohm
    R_th_lower = 0.5 * (2.40 + 4.20) # 3.3000 Ohm

    results, step_sizes = [], []
    for T in temps:
        up, dn = get_aligned_sweeps(df_all[df_all["Temperature_K"] == T])
        dI = np.abs(np.diff(up["I"].values))
        if np.any(dI > 0.005):
            step_sizes.append(np.median(dI[dI > 0.005]))

        ic_u = find_threshold_crossing(up, R_th_upper, "up")
        ic_d = find_threshold_crossing(dn, R_th_upper, "down")
        ic_mean = 0.5 * (ic_u + ic_d) if (np.isfinite(ic_u) and np.isfinite(ic_d)) else np.nan
        hyst = 0.5 * abs(ic_u - ic_d) if np.isfinite(ic_mean) else np.nan
        results.append({"T_K": T, "Ic_up": ic_u, "Ic_dn": ic_d, "Ic_mean": ic_mean, "hyst": hyst})

    res_df = pd.DataFrame(results)
    half_step = 0.5 * float(np.median(step_sizes))
    res_df["dIc"] = np.sqrt(res_df["hyst"] ** 2 + half_step ** 2)
    print(res_df.to_string(index=False))

    sub = res_df[(res_df["T_K"] >= 3.30) & (res_df["T_K"] <= 3.75)].dropna(subset=["Ic_mean"])
    I0, sI0, Tc, sTc, r2 = fit_parabolic_law(sub["T_K"], sub["Ic_mean"])
    print(f"\nParabolic fit (3.30-3.75 K): I_0 = {I0:.3f} ± {sI0:.3f} A, T_c = {Tc:.3f} ± {sTc:.3f} K, R^2 = {r2:.4f}")