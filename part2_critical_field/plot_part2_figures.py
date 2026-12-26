"""
Part II - report figures for the critical field of the thin Sn film
====================================================================
Produces:
    output/fig_part2_map.pdf  (Fig. 4)  (a) R_Sn(H) up-sweeps at all 17 temperatures;
                                        (b) R_Sn as a colour map in the (T, H) plane, with the
                                            extracted critical fields (the film's phase diagram)
    output/fig_part2_hc.pdf   (Fig. 5)  (a) H_c(T) with three models: a thin film in a slightly
                                            tilted field (Tinkham's angular formula), a thin film in an
                                            exactly parallel field, and the bulk parabolic law;
                                        (b) residuals of the three models

Models (u = 1 - T/T_c):
    parallel thin film      H = A sqrt(u)                      [GL, d << lambda]
    tilted thin film        H sin(th)/H_perp + (H cos(th)/H_par)^2 = 1,
                            H_par = A sqrt(u), H_perp = B u     [Tinkham]
                            Only B/sin(th) is fixed by the data (cos(th) ~ 1), so it is fitted as
                            one parameter B_eff = B / sin(th).
    bulk parabolic law      H = H0 (1 - (T/T_c)^2)
The empirical power law H = H0 u^beta is also fitted, as a summary of the curvature.

Inputs: the raw sweeps (via extract_critical_fields.py in this folder) and
data/fit_inputs/critic_field.xlsx (the table fitted in critical_field_fit.ipynb).

Run:  python plot_part2_figures.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.odr import ODR, Model, RealData

import extract_critical_fields as ec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
FIT_TABLE = os.path.join(HERE, "..", "data", "fit_inputs", "critic_field.xlsx")
K = 600.0                            # Gauss per ampere
R_PLAT, R_MIN = 4.20, 2.405          # plateau and low-T offset quoted in the report [Ohm]
HC0_BULK, TC_BULK = 309.0, 3.72      # bulk Sn [Gauss, K]

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8c8c8c", "#222222"
RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#cce3fd", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"])
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.5, "lines.linewidth": 1.3})


def powerlaw(A, T):
    return A[0] * np.clip(1.0 - T / A[1], 0.0, None) ** A[2]


def parabola(A, T):
    return A[0] * (1.0 - (T / A[1]) ** 2)


def tilted(A, T):
    """Thin film in a field tilted from the film plane: solves H/B_eff/u + (H/(A sqrt(u)))^2 = 1."""
    u = np.clip(1.0 - np.asarray(T, float) / A[1], 1e-12, None)
    a, b = 1.0 / (A[0] ** 2 * u), 1.0 / (A[2] * u)
    return np.where(np.asarray(T) < A[1], (-b + np.sqrt(b * b + 4 * a)) / (2 * a), 0.0)


def sqrt_law(A, T):
    return A[0] * np.sqrt(np.clip(1.0 - T / A[1], 0.0, None))


def fit(f, beta0, T, dT, H, dH):
    out = ODR(RealData(T, H, sx=dT, sy=dH), Model(f), beta0=beta0).run()
    return out.beta, out.sd_beta


def plot_map(df_all, R_N, Tc_pts, Hc_pts, A_pow):
    temps = sorted(df_all["Temperature_K"].unique())
    norm = Normalize(min(temps), max(temps))
    R_th = 0.5 * (R_PLAT + R_N)
    H_edges = np.linspace(0, K * 1.40, 281)
    H_grid = 0.5 * (H_edges[1:] + H_edges[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})
    # (a) curves
    a = ax[0]
    Rmap = []
    for T in temps:
        up, _ = ec.get_aligned_sweeps(df_all[df_all["Temperature_K"] == T])
        up = up.sort_values("I").drop_duplicates(subset="I")
        a.plot(K * up["I"], up["R"], color=RAMP(0.15 + 0.85 * norm(T)), lw=1.1)
        Rmap.append(np.interp(H_grid, K * up["I"].values, up["R"].values, right=np.nan))
    for val, lab in ((R_N, "$R_N$"), (R_th, "$R_{\\mathrm{th}}$"), (R_PLAT, "$R_{\\mathrm{plat}}$"),
                     (R_MIN, "$R_{\\min}$")):
        a.axhline(val, ls="--", color=GREY, lw=0.7)
        a.text(K * 1.415, val, lab, va="center", fontsize=7.5, color=INK)
    a.set_xlim(0, K * 1.41)
    a.set_xlabel("applied field $H$ [Gauss]")
    a.set_ylabel("$R_{\\mathrm{Sn}}$ [$\\Omega$]")
    a.set_title("(a) up-sweeps, 2.40–4.21 K", loc="left")
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list(
        "r", [RAMP(0.15 + 0.85 * x) for x in np.linspace(0, 1, 50)]), norm=norm)
    cb = fig.colorbar(sm, ax=a, pad=0.13, fraction=0.05)
    cb.set_label("$T$ [K]")
    # (b) colour map in the (T, H) plane
    b = ax[1]
    Tarr = np.array(temps)
    edges = np.concatenate([[Tarr[0] - 0.05], 0.5 * (Tarr[1:] + Tarr[:-1]), [Tarr[-1] + 0.05]])
    pm = b.pcolormesh(edges, H_edges, np.array(Rmap).T, cmap="Greys", vmin=R_MIN, vmax=R_N,
                      shading="flat", rasterized=True)
    Tg = np.linspace(3.2, A_pow[1], 400)
    b.plot(Tg, tilted(A_pow, Tg), color=ORANGE, lw=1.4, label="tilted thin film")
    b.plot(Tc_pts, Hc_pts, "o", ms=4, color=BLUE, mec="white", mew=0.6, label="$H_c$ ($R = R_{\\mathrm{th}}$)")
    b.set_xlim(2.35, 4.26); b.set_ylim(0, K * 1.40)
    b.set_xlabel("bath temperature $T$ [K]")
    b.set_ylabel("applied field $H$ [Gauss]")
    b.set_title("(b) $R_{\\mathrm{Sn}}(T, H)$", loc="left")
    b.grid(False)
    b.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower left")
    cb2 = fig.colorbar(pm, ax=b, pad=0.02, fraction=0.05)
    cb2.set_label("$R_{\\mathrm{Sn}}$ [$\\Omega$]")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig_part2_map.pdf"))
    plt.close(fig)


def plot_hc(T, dT, H, dH, A_tilt, A_sqrt, A_par, hc_380, dhc_380):
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    a, b = ax
    Tg = np.linspace(3.25, 3.95, 300)
    a.plot(Tg, tilted(A_tilt, Tg), color=ORANGE, label="thin film, tilted field")
    a.plot(Tg, sqrt_law(A_sqrt, Tg), ls="-.", color="#7b4fd6", lw=1.1, label="thin film, parallel field")
    a.plot(Tg, np.clip(parabola(A_par, Tg), 0, None), ls="--", color=GREY, label="parabolic law")
    a.plot(Tg, np.clip(parabola((HC0_BULK, TC_BULK), Tg), 0, None), ls=":", color=INK, label="bulk Sn (309 G, 3.72 K)")
    a.errorbar(T, H, yerr=dH, fmt="o", ms=3.5, color=BLUE, capsize=1.5, lw=0.8, label="film data")
    a.errorbar([3.80], [hc_380], yerr=[dhc_380], fmt="o", ms=3.5, mfc="white", color=BLUE, capsize=1.5,
               lw=0.8, label="3.80 K (not fitted)")
    a.set_ylabel("$H_c$ [Gauss]")
    a.set_ylim(-20, 880)
    a.set_title("(a) critical field of the Sn film", loc="left")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.05))
    b.axhline(0, ls="-", color="#cccccc", lw=0.8)
    b.errorbar(T - 0.008, H - tilted(A_tilt, T), yerr=dH, fmt="o", ms=3.5, color=ORANGE, capsize=1.5, lw=0.8,
               label="tilted")
    b.errorbar(T, H - sqrt_law(A_sqrt, T), yerr=dH, fmt="D", ms=3, color="#7b4fd6", capsize=1.5, lw=0.8,
               label="parallel")
    b.errorbar(T + 0.008, H - parabola(A_par, T), yerr=dH, fmt="s", ms=3.5, mfc="white", color=GREY,
               capsize=1.5, lw=0.8, label="parabolic")
    b.set_xlabel("bath temperature $T$ [K]")
    b.set_ylabel("data $-$ fit [Gauss]")
    b.set_title("(b) residuals", loc="left")
    b.legend(frameon=False, loc="upper left", ncol=3, columnspacing=0.8, handletextpad=0.3)
    b.set_ylim(-55, 58)
    b.set_xlim(3.25, 3.85)
    fig.tight_layout(pad=0.3, h_pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_part2_hc.pdf"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df_all = ec.load_measurements()
    R_N = ec.compute_endpoints(df_all)["R_N"][0]
    R_th = 0.5 * (R_PLAT + R_N)

    d = pd.read_excel(FIT_TABLE)
    T, dT, H, dH = (d.iloc[:, i].values for i in range(4))
    A_pow, E_pow = fit(powerlaw, (2800.0, 3.92, 2.0), T, dT, H, dH)
    A_par, E_par = fit(parabola, (2800.0, 3.92), T, dT, H, dH)
    print("Power law:     H_c0 = %.0f +/- %.0f G, T_c = %.3f +/- %.3f K, exponent = %.3f +/- %.3f"
          % (A_pow[0], E_pow[0], A_pow[1], E_pow[1], A_pow[2], E_pow[2]))
    print("Parabolic law: H_c0 = %.0f +/- %.0f G, T_c = %.3f +/- %.3f K" % (A_par[0], E_par[0], A_par[1], E_par[1]))
    A_sqrt, _ = fit(sqrt_law, (2200.0, 3.78), T, dT, H, dH)
    A_tilt, E_tilt = fit(tilted, (2900.0, 3.84, 1.2e4), T, dT, H, dH)
    lam = A_tilt[0] / (np.sqrt(24) * HC0_BULK)
    print("Parallel thin film: A = %.0f G, T_c = %.3f K  -> lambda0/d = %.2f"
          % (A_sqrt[0], A_sqrt[1], A_sqrt[0] / (np.sqrt(24) * HC0_BULK)))
    print("Tilted thin film:   A = %.0f G, T_c = %.3f K, B_eff = B/sin(theta) = %.0f G  -> lambda0/d = %.2f"
          % (A_tilt[0], A_tilt[1], A_tilt[2], lam))
    for B in (1200.0, 2700.0):
        print("   if H_perp(0) = %.0f G, the tilt is %.1f deg" % (B, np.degrees(np.arcsin(B / A_tilt[2]))))
    for name, f, A in (("tilted", tilted, A_tilt), ("parallel", sqrt_law, A_sqrt), ("parabola", parabola, A_par),
                       ("power law", powerlaw, A_pow)):
        r = H - f(A, T)
        print("Residuals %-9s rms %5.1f G:" % (name, np.sqrt(np.mean(r ** 2))), np.round(r, 1))
    print("Residuals (power law):", np.round(H - powerlaw(A_pow, T), 1))
    print("Residuals (parabola): ", np.round(H - parabola(A_par, T), 1), " typical error bar:", np.round(np.median(dH), 1))
    t = 3.30 / A_pow[1]
    print("Bulk-like H_c at 3.30 K: %.0f G (with T_c = 3.72 K), %.0f G (same reduced temperature t = %.3f)"
          % (HC0_BULK * (1 - (3.30 / TC_BULK) ** 2), HC0_BULK * (1 - t ** 2), t))

    # The 3.80 K point: shown but not fitted (the film is already in its transition at H = 0).
    up, dn = ec.get_aligned_sweeps(df_all[df_all["Temperature_K"] == 3.80])
    i_u, i_d = ec.find_threshold_crossing(up, R_th, "up"), ec.find_threshold_crossing(dn, R_th, "down")
    steps = []
    for Tk in sorted(df_all["Temperature_K"].unique()):
        u, _ = ec.get_aligned_sweeps(df_all[df_all["Temperature_K"] == Tk])
        dI = np.abs(np.diff(u["I"].values))
        if np.any(dI > 0.005):
            steps.append(np.median(dI[dI > 0.005]))
    hc_380 = K * 0.5 * (i_u + i_d)
    dhc_380 = K * np.hypot(0.5 * abs(i_u - i_d), 0.5 * float(np.median(steps)))

    # Zero-field resistance at the start of each sweep (two-component film)
    for Tk in (3.30, 3.50, 3.60, 3.65, 3.75, 3.80, 4.21):
        u, _ = ec.get_aligned_sweeps(df_all[df_all["Temperature_K"] == Tk])
        print("R(H=0) at %.2f K = %.2f Ohm" % (Tk, u["R"].values[0]))

    plot_map(df_all, R_N, T, H, A_tilt)
    plot_hc(T, dT, H, dH, A_tilt, A_sqrt, A_par, hc_380, dhc_380)
    print("Saved figures to", OUT)


if __name__ == "__main__":
    main()
