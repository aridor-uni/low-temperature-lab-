"""
Part III - Pb core: parabolic law, Pb thermometry, demagnetization estimate, report figures
============================================================================================
Uses the critical fields extracted by magnetization_analysis.py (same folder) and produces:

    1. Console output: the numbers quoted in the report
         - Pb parabolic-law amplitude with T_c fixed at 7.19 K (and at 8.9 K), run by run;
         - the temperatures T_Pb that the Pb core indicates for Runs 4 and 5;
         - the demagnetization factor N of the Pb core from the ratio of the
           intermediate-state spike to the Meissner baseline of the pickup voltage.
    2. output/fig_part3_magnetization.pdf  (Fig. 6): pickup voltage and -M(H), Run 2 (2.20 K)
    3. output/fig_part3_pb.pdf             (Fig. 7): H_c of the Pb core vs T^2

Run:  python pb_fit_and_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import magnetization_analysis as ma

OUT = Path(__file__).resolve().parent / "output"
SIGMA_HC = 6.0          # spread of H_c,avg of the Pb core between up and down sweeps [Gauss]
TC_BULK_PB = 7.19       # bulk T_c of pure Pb [K]
TC_MANUAL = 8.9         # T_c quoted in the lab manual for this core [K]
HC0_BULK_PB = 803.0     # bulk H_c(0) of pure Pb [Gauss]

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#222222"
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.5, "lines.linewidth": 1.3})


def parabola(T, H0, Tc):
    return H0 * (1.0 - (T / Tc) ** 2)


def fit_fixed_tc(T, Hc, Tc):
    """Least-squares amplitude H0 for H_c = H0 (1 - (T/Tc)^2) with Tc fixed (equal weights)."""
    g = 1.0 - (np.asarray(T) / Tc) ** 2
    H0 = np.sum(g * Hc) / np.sum(g * g)
    return H0, SIGMA_HC / np.sqrt(np.sum(g * g))


def t_pb(Hc, H0, dH0, Tc):
    """Invert the parabolic law: T = Tc sqrt(1 - Hc/H0), with the propagated spread."""
    h = Hc / H0
    T = Tc * np.sqrt(1.0 - h)
    dh = h * np.hypot(SIGMA_HC / Hc, dH0 / H0)
    return T, Tc / (2.0 * np.sqrt(1.0 - h)) * dh


def process_run(path):
    """Pickup voltage relative to the hold at H_max, and -M(H) normalized to unit Meissner slope."""
    t, H, V_mV, _, _ = ma.load_and_integrate_curve(path)
    V = V_mV * 1000.0                                  # [uV]
    hold = H > H.max() - 5.0
    i0 = int(np.argmax(hold))
    i1 = len(H) - 1 - int(np.argmax(hold[::-1]))
    V0 = float(np.median(V[hold]))
    Vr = V - V0
    Q = -np.concatenate([[0.0], np.cumsum(0.5 * (Vr[1:] + Vr[:-1]) * np.diff(t))])
    up = np.arange(len(H)) <= i0
    dn = np.arange(len(H)) >= i1
    m = up & (H > 100) & (H < 400)                    # Meissner regime of the up-sweep
    k, b = np.polyfit(H[m], Q[m], 1)
    M = (Q - b) / k
    rate = np.polyfit(t[m], H[m], 1)[0]               # sweep rate [Gauss/s]
    return dict(t=t - t[0], H=H, V=Vr, M=M, up=up, dn=dn, rate=rate, dt=np.median(np.diff(t)),
                hold=(t[i0] - t[0], t[i1] - t[0]), meissner=m)


def demag_estimate(r):
    """Meissner baseline, intermediate-state spike, and N = 1/(1 + spike/|baseline|)."""
    base = float(np.median(r["V"][r["meissner"]]))
    up = np.where(r["up"])[0]
    j = up[int(np.argmax(r["V"][up]))]
    spike = float(r["V"][j])
    ratio = spike / abs(base)
    return dict(base=base, spike=spike, H_spike=float(r["H"][j]), ratio=ratio, N=1.0 / (1.0 + ratio),
                step=r["rate"] * r["dt"])


def plot_magnetization(metrics_run2):
    run = ma.ALL_PAIRS[1]
    r2 = process_run(ma.DATA_DIR / run[3])            # Type II core
    r1 = process_run(ma.DATA_DIR / run[4])            # Type I (Pb) core
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))
    rows = [(r2, "type II core", [metrics_run2["Hc1_II"]], "$H_{c1}$"),
            (r1, "type I (Pb) core", [metrics_run2["Hc_I_up"], metrics_run2["Hc_I_dn"]], "$H_c$")]
    for i, (r, name, marks, mlabel) in enumerate(rows):
        a = ax[i, 0]
        a.axvspan(*r["hold"], color="#eeeeee", lw=0, label="hold at $H_{\\max}$")
        a.plot(r["t"][r["up"]], r["V"][r["up"]], color=BLUE, label="up-sweep")
        a.plot(r["t"][r["dn"]], r["V"][r["dn"]], color=ORANGE, label="down-sweep")
        a.set_title(f"({'ac'[i]}) {name}: pickup voltage", loc="left")
        a.set_xlabel("time [s]")
        a.set_ylabel("$V - V_0$ [$\\mu$V]")
        a.legend(frameon=False, loc="upper right" if i == 0 else "lower right")
        b = ax[i, 1]
        hh = np.linspace(0, r["H"].max(), 50)
        b.plot(hh, hh, ls="--", color=GREY, lw=0.9, label="complete expulsion")
        b.plot(r["H"][r["up"]], r["M"][r["up"]], color=BLUE, label="up-sweep")
        b.plot(r["H"][r["dn"]], r["M"][r["dn"]], color=ORANGE, label="down-sweep")
        for h in marks:
            b.axvline(h, ls=":", color=INK, lw=0.9)
        b.set_ylim(-60, max(r["H"].max(), r["M"].max()) * 1.08)
        b.text(marks[0] + 12, b.get_ylim()[1] * 0.94, mlabel, va="top", fontsize=8, color=INK)
        b.set_title(f"({'bd'[i]}) {name}: magnetization", loc="left")
        b.set_xlabel("applied field $H$ [Gauss]")
        b.set_ylabel("$-M$ [Gauss]")
        b.legend(frameon=False, loc="upper left")
    # Pb pickup: mark the Meissner baseline and the intermediate-state spike used for N
    d = demag_estimate(r1)
    a = ax[1, 0]
    a.axhline(d["base"], color=INK, lw=0.6, ls=":")
    a.text(0.02, 0.06, "Meissner baseline %.0f $\\mu$V" % d["base"], transform=a.transAxes, fontsize=7.5)
    jt = r1["t"][r1["up"]][int(np.argmax(r1["V"][r1["up"]]))]
    a.annotate("intermediate-state\nspike %.0f $\\mu$V" % d["spike"], xy=(jt, d["spike"]),
               xytext=(2, d["spike"] * 0.62), fontsize=7.5, ha="left",
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
    fig.savefig(OUT / "fig_part3_magnetization.pdf")
    plt.close(fig)


def plot_pb(fine, coarse, H0):
    fig, a = plt.subplots(figsize=(3.4, 2.7))
    T2 = np.linspace(0, TC_BULK_PB ** 2, 200)
    a.plot(T2, parabola(np.sqrt(T2), HC0_BULK_PB, TC_BULK_PB), ls=":", color=INK,
           label="bulk Pb (803 G, 7.19 K)")
    a.plot(T2, parabola(np.sqrt(T2), H0, TC_BULK_PB), color=INK, lw=1.1,
           label="$H_{c0}$ = %.0f G, $T_c$ = 7.19 K" % H0)
    a.errorbar(fine["T"] ** 2, fine["Hc"], yerr=SIGMA_HC, fmt="o", ms=4, color=BLUE, capsize=1.5, lw=0.8,
               label="Runs 1-3 (fine gauge)")
    a.errorbar(coarse["T"] ** 2, coarse["Hc"], yerr=SIGMA_HC, fmt="s", ms=4, mfc="white", color=ORANGE,
               capsize=1.5, lw=0.8, label="Runs 4-5, coarse gauge reading")
    a.errorbar(coarse["T_Pb"] ** 2, coarse["Hc"], yerr=SIGMA_HC, fmt="s", ms=4, color=ORANGE, capsize=1.5,
               lw=0.8, label="Runs 4-5, at $T_{\\mathrm{Pb}}$")
    for x0, x1, y in zip(coarse["T"] ** 2, coarse["T_Pb"] ** 2, coarse["Hc"]):
        a.annotate("", xy=(x1 - 0.12, y), xytext=(x0 + 0.12, y),
                   arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    a.set_xlim(4, 10)
    a.set_ylim(470, 720)
    a.set_xlabel("$T^2$ [K$^2$]")
    a.set_ylabel("$H_c$ of the Pb core [Gauss]")
    a.legend(frameon=False, loc="lower left", handlelength=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_part3_pb.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = [ma.extract_pair_metrics(p) for p in ma.ALL_PAIRS]
    # H_c,avg rounded to 1 Gauss, i.e. exactly the values printed in Table IV.
    fine = {"T": np.array([r["T_nom"] for r in rows[:3]]),
            "Hc": np.round([r["Hc_I_avg"] for r in rows[:3]])}
    coarse = {"T": np.array([r["T_nom"] for r in rows[3:5]]),
              "Hc": np.round([r["Hc_I_avg"] for r in rows[3:5]])}

    results = {}
    for Tc in (TC_BULK_PB, TC_MANUAL):
        H0, dH0 = fit_fixed_tc(fine["T"], fine["Hc"], Tc)
        per_run = fine["Hc"] / (1 - (fine["T"] / Tc) ** 2)
        T, dT = t_pb(coarse["Hc"], H0, dH0, Tc)
        results[Tc] = (H0, dH0, T)
        print(f"T_c = {Tc} K:  H_c0 = {H0:.0f} +/- {dH0:.0f} G  "
              f"(Runs 1-3 separately: {', '.join(f'{x:.0f}' for x in per_run)} G)")
        print(f"   T_Pb Run 4 = {T[0]:.2f} +/- {dT[0]:.2f} K (gauge {coarse['T'][0]} K), "
              f"Run 5 = {T[1]:.2f} +/- {dT[1]:.2f} K (gauge {coarse['T'][1]} K)")
    H0 = results[TC_BULK_PB][0]
    print(f"Amplitude deficit: 1 - {H0:.0f}/{HC0_BULK_PB:.0f} = {1 - H0 / HC0_BULK_PB:.3f}")

    print("Demagnetization estimate from the Pb pickup voltage (up-sweeps):")
    for p in ma.ALL_PAIRS[:5]:
        d = demag_estimate(process_run(ma.DATA_DIR / p[4]))
        print(f"   {p[0]:<20s} baseline {d['base']:6.1f} uV, spike {d['spike']:6.1f} uV at {d['H_spike']:5.0f} G, "
              f"ratio {d['ratio']:5.1f} -> N = {d['N']:.3f}   (field step per sample {d['step']:.0f} G)")

    coarse["T_Pb"] = results[TC_BULK_PB][2]
    plot_magnetization(rows[1])
    plot_pb(fine, coarse, H0)
    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()
