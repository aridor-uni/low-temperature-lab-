"""
Part I - report figure (Fig. 3): carbon thermometer and zero-field transition of the Sn film
============================================================================================
Reads the hand-recorded lab log (manometer temperature, carbon resistance, Sn resistance)
and the fit tables used by the notebooks, repeats the two ODR fits of the notebooks
(carbon_calibration.ipynb and sn_zero_field_transition.ipynb), and draws:
    (a) carbon resistance vs. bath temperature, including the readings taken on the 1 kOhm
        range (1 mA test current) before the meter switched to the 10 kOhm range (100 uA),
        with the Clement-Quinnell calibration curve;
    (b) temperature residuals of the calibration;
    (c) four-wire resistance of the Sn film vs. bath temperature, with the tanh fit
        of the lower transition step.
It also prints the numbers quoted in the text (fit results, self-heating estimate).

Run:  python plot_part1_figure.py      ->  output/fig_part1.pdf
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy.odr import ODR, Model, RealData

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "output")
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#222222"
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.5, "lines.linewidth": 1.4})


def read_lab_log():
    path = glob.glob(os.path.join(DATA, "lab_log", "*.xlsx"))[0]
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[2]   # sheet "Part 2 - Tc and calibration"
    # Rows 10-58 hold the main table (4.16 K -> 2.10 K); rows below it are a separate block.
    rows = [r for r in ws.iter_rows(min_row=10, max_row=58, values_only=True) if isinstance(r[0], (int, float))]
    P, T, R_c, R_sn = (np.array([r[i] for r in rows], float) for i in range(4))
    return P, T, R_c * 1000.0, R_sn                                     # R_c in Ohm


def carbon_model(A, R_kohm):
    L = np.log(1000.0 * R_kohm)
    return 1.0 / (A[0] / L + A[1] + A[2] * L)


def tanh_model(A, T):
    return A[0] + 0.5 * A[1] * (1.0 + np.tanh((T - A[2]) / A[3]))


def odr(path, f, beta0):
    d = pd.read_excel(path)
    x, dx, y, dy = (d.iloc[:, i].values for i in range(4))
    out = ODR(RealData(x, y, sx=dx, sy=dy), Model(f), beta0=beta0).run()
    return d, out


def main():
    os.makedirs(OUT, exist_ok=True)
    P, T, Rc, Rsn = read_lab_log()

    dc, oc = odr(os.path.join(DATA, "fit_inputs", "carbon.xlsx"), carbon_model, (0.15, -0.15, 0.3))
    ds, os_ = odr(os.path.join(DATA, "fit_inputs", "SN.xlsx"), tanh_model, (9.55, 1.74, 3.60, 0.05))
    A, S = oc.beta, os_.beta
    print("Carbon calibration: a0 = %.1f, a1 = %.2f, a2 = %.3f (1/K)" % tuple(A))
    print("Sn lower step: R_low = %.3f Ohm, step = %.3f Ohm, Tc = %.3f +/- %.3f K, width a3 = %.3f K"
          % (S[0], S[1], S[2], os_.sd_beta[2], S[3]))

    # Self-heating: readings on the 1 kOhm range (1 mA) vs. the calibration
    pre = Rc < 1200.0
    T_res = carbon_model(A, Rc[pre] / 1000.0)
    P_heat = (1e-3) ** 2 * Rc[pre]
    print("1 mA readings: bath %.2f-%.2f K, resistor (from calibration) %.2f-%.2f K, P = %.2f-%.2f mW"
          % (T[pre].min(), T[pre].max(), T_res.min(), T_res.max(), 1e3 * P_heat.min(), 1e3 * P_heat.max()))
    k_th = (T_res[-1] - T[pre][-1]) / P_heat[-1]                       # [K/W]
    print("Thermal resistance resistor-bath at 3.44 K: %.2f K/mW" % (k_th * 1e-3))
    for R in (2400.0, 4840.0):
        print("  100 uA on %.0f Ohm: P = %.0f uW -> warming ~ %.0f mK" % (R, 1e6 * 1e-8 * R, 1e3 * k_th * 1e-8 * R))

    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1.05, 0.9, 1.1]})
    # (a) carbon resistance vs bath temperature
    a = ax[0]
    used = (Rc >= 1200.0) & (T >= 2.29)
    low = (Rc >= 1200.0) & (T < 2.29)
    Rg = np.linspace(2.35, 5.0, 200)
    a.plot(carbon_model(A, Rg), Rg, color=ORANGE)                     # calibration fit (see caption)
    a.plot(T[used], Rc[used] / 1000, "o", ms=3.5, color=BLUE, label="100 $\\mu$A")
    a.plot(T[pre], Rc[pre] / 1000, "s", ms=3.5, mfc="white", color=BLUE, label="1 mA (self-heated)")
    a.plot(T[low], Rc[low] / 1000, "x", ms=4, color=GREY, label="excluded")
    a.set_xlabel("bath temperature $T$ [K]")
    a.set_ylabel("$R_{\\mathrm{carbon}}$ [k$\\Omega$]")
    a.set_title("(a) carbon resistor", loc="left")
    a.legend(frameon=False, loc="lower left", handlelength=1.2)
    # (b) residuals
    b = ax[1]
    x, dx, y, dy = (dc.iloc[:, i].values for i in range(4))
    b.axhline(0, ls="--", color=GREY, lw=0.8)
    b.errorbar(y, 1000 * (y - carbon_model(A, x)), yerr=1000 * dy, fmt="o", ms=3, color=BLUE, capsize=1.5, lw=0.8)
    b.set_xlabel("bath temperature $T$ [K]")
    b.set_ylabel("$T - T_{\\mathrm{fit}}$ [mK]")
    b.set_title("(b) calibration residuals", loc="left")
    # (c) Sn film resistance vs temperature
    c = ax[2]
    Tg = np.linspace(3.38, 3.80, 200)
    c.plot(Tg, tanh_model(S, Tg), color=ORANGE, label="tanh fit, step B")
    c.plot(T, Rsn, "o", ms=3, color=BLUE, label="Sn film (4-wire)")
    hiA, loA = Rsn[T >= 3.9].mean(), Rsn[np.isclose(T, 3.80)][0]
    c.annotate("", xy=(3.85, loA), xytext=(3.85, hiA), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
    c.text(3.80, 0.5 * (hiA + loA), "A: %.2f $\\Omega$\n$T_c\\approx3.85$ K" % (hiA - loA),
           ha="right", va="center", fontsize=7.5)
    c.annotate("", xy=(3.42, S[0]), xytext=(3.42, S[0] + S[1]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
    c.text(3.37, S[0] + 0.5 * S[1], "B: %.2f $\\Omega$\n$T_c=3.60$ K" % S[1], ha="right", va="center", fontsize=7.5)
    c.set_xlim(2.0, 4.25)
    c.set_xlabel("bath temperature $T$ [K]")
    c.set_ylabel("$R_{\\mathrm{Sn}}$ [$\\Omega$]")
    c.set_title("(c) Sn film, zero field", loc="left")
    c.legend(frameon=False, loc="upper left", handlelength=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig_part1.pdf"))
    print("Saved", os.path.join(OUT, "fig_part1.pdf"))


if __name__ == "__main__":
    main()
