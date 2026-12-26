# Superconductivity of a Thin Tin Film and of Bulk Cores Studied with Cryogenic Transport and Inductive Measurements

Daniel Borikov, Aridor Joskowich, and Sara P. Gandelman
Department of Physics and Astronomy, Tel Aviv University

## About this repository

This repository contains the raw data and analysis code for our low-temperature laboratory paper.
Using a liquid-⁴He cryostat, we calibrated a carbon-resistor thermometer against the helium vapor pressure (and estimated its self-heating) and measured the zero-field transition of a thin tin (Sn) film, which becomes superconducting in two steps.
We then measured the critical field H_c(T) of the film in a parallel magnetic field and compared it with bulk and thin-film theory.
Finally, we measured the magnetization curves of a Type I (Pb) and a Type II superconducting core with a differential pair of pickup coils, estimated the demagnetization factor of the Pb core, and used its critical field as an internal thermometer.
Every number and figure in the paper can be regenerated from the files below.

## Repository structure

```
data/
  lab_log/Low_Temp_Experiment_Lab_Log-v2.xlsx   Hand-written lab log (manometer readings, carbon and Sn resistance vs. T)
  fit_inputs/                                   Small tables read by the Colab notebooks (see below)
  part1_carbon_resistor_raw/                    PhysDAQ acquisitions from the Part I session (resistor calibration)
  part2_critical_field_raw/<T>/                 PhysDAQ field sweeps of the Sn film, one folder per bath temperature T [K]
  part3_magnetization_raw/                      PhysDAQ pickup-coil sweeps, Type I and Type II cores (Part III)
part1_thermometry_and_Tc/
  carbon_calibration.ipynb
  sn_zero_field_transition.ipynb
  plot_part1_figure.py
part2_critical_field/
  extract_critical_fields.py
  critical_field_fit.ipynb
  plot_part2_figures.py
part3_magnetization/
  magnetization_analysis.py
  pb_fit_and_figures.py
requirements.txt
```

Each PhysDAQ acquisition consists of five files: `*_data.csv` (the time-stamped readings used by the analysis), `*_measurements.csv`, `*_metadata.csv`, `*_metadata.txt` (instrument settings: two Agilent/HP 34401A multimeters on GPIB 22 and 23) and `*_events.txt`.

## Files

### Part I — Carbon thermometer calibration and zero-field T_c of Sn

**`part1_thermometry_and_Tc/carbon_calibration.ipynb`**
Fits the Clement–Quinnell relation 1/T = a₀/ln R + a₁ + a₂ ln R to the carbon-resistor readings, using orthogonal distance regression (ODR) with errors in both R and T.
- Input: `carbon.xlsx` (columns R [kΩ], ΔR [kΩ], T [K], ΔT [K]; 22 points between 2.30 K and 3.40 K, taken from the lab log after the multimeter range switch).
- Output: the calibration constants a₀, a₁, a₂ quoted in Sec. III A and a fit/residual plot.

**`part1_thermometry_and_Tc/sn_zero_field_transition.ipynb`**
Fits the zero-field resistive transition of the Sn film with R(T) = a₀ + (a₁/2)[1 + tanh((T − a₂)/a₃)], where a₂ is the midpoint T_c.
- Input: `SN.xlsx` (columns T [K], ΔT [K], R [Ω], ΔR [Ω]; 15 points from the lab log).
- Output: T_c and width of the lower step (step B) of the transition.

**`part1_thermometry_and_Tc/plot_part1_figure.py`**
Repeats the two fits above, draws Fig. 3 (carbon resistance with the self-heated 1 mA readings, calibration residuals, and the two-step zero-field transition of the film), and prints the self-heating estimate of Sec. IV A (power, effective thermal resistance, heating at 100 µA).
- Input: the lab log and `carbon.xlsx`, `SN.xlsx`.
- Output: `part1_thermometry_and_Tc/output/fig_part1.pdf` (Fig. 3).
- Run: `python plot_part1_figure.py`

### Part II — Critical field H_c(T) of the thin Sn film

**`part2_critical_field/extract_critical_fields.py`**
Reads the raw field sweeps from `data/part2_critical_field_raw/`, aligns the magnet-current and four-wire-resistance readings in time, and finds the critical current I_c on the up- and down-sweep at each temperature. The criterion is the midpoint R_th = (R_plat + R_N)/2 ≈ 6.675 Ω between the intermediate plateau and the normal-state resistance. The uncertainty combines the up/down hysteresis with half the current step.
- Output (console): I_c (up, down, mean) and ΔI_c for every temperature. The critical field is H_c = 600 Gauss/A × I_c.
- Run: `python extract_critical_fields.py`

**`part2_critical_field/critical_field_fit.ipynb`**
Fits H_c(T) = a₀ (1 − T/a₁)^a₂ (free exponent) to the eight points between 3.30 K and 3.75 K with ODR.
- Input: `critic_field.xlsx` (columns T [K], ΔT [K], H_c [Gauss], ΔH_c [Gauss]; produced from the output of `extract_critical_fields.py`).
- Output: H_c0, T_c and the exponent of the empirical power law (Sec. III B). Changing the fit function to the parabolic law a₀[1 − (T/a₁)²] gives the parabolic comparison fit.

**`part2_critical_field/plot_part2_figures.py`**
Draws the R_Sn(H) up-sweeps at all 17 temperatures and the map of R_Sn in the (T, H) plane (Fig. 4), and fits `critic_field.xlsx` with three models: thin film in a tilted field (Tinkham's angular formula), thin film in a parallel field (square-root law), and the bulk parabolic law, with their residuals (Fig. 5). It also prints the empirical power law and the zero-field resistance at the start of the sweeps used in Sec. IV B. It imports the functions of `extract_critical_fields.py`.
- Output: `part2_critical_field/output/fig_part2_map.pdf` (Fig. 4) and `fig_part2_hc.pdf` (Fig. 5).
- Run: `python plot_part2_figures.py`

### Part III — Magnetization of Type I (Pb) and Type II cores

**`part3_magnetization/magnetization_analysis.py`**
For each of the six runs, interpolates the magnet current onto the pickup-voltage timestamps, removes the zero-field voltage offset and integrates the voltage in time to obtain a signal proportional to −M(H). It then extracts H_c1 of the Type II core (maximum of −M on the up-sweep) and H_c of the Pb core on the up- and down-sweeps (where −M crosses halfway between its peak and its normal-state level).
- Input: `data/part3_magnetization_raw/` (the script lists the 12 files it uses with their run labels).
- Output (console): the critical fields of all runs (Table II), plus two diagnostic figures in `part3_magnetization/output/`.
- Run: `python magnetization_analysis.py`

**`part3_magnetization/pb_fit_and_figures.py`**
Uses the critical fields of `magnetization_analysis.py` (rounded to 1 Gauss as printed in Table II) to fit the parabolic law H_c = H_c0[1 − (T/T_c)²] to the three fine-manometer runs of the Pb core with T_c fixed at 7.19 K (pure Pb) and at 8.9 K (lab manual), and inverts the law to obtain the temperatures T_Pb of Runs 4 and 5. It also estimates the demagnetization factor N of the Pb core from the ratio of the intermediate-state spike to the Meissner baseline of the pickup voltage, N = 1/(1 + ratio). For Fig. 6 the voltage offset V₀ is taken from the hold at H_max, and −M(H) is normalized to unit slope in the Meissner regime (100–400 Gauss of the up-sweep).
- Output (console): H_c0 for each T_c, T_Pb of Runs 4–5 (Table II) and N for Runs 1–5 (Sec. IV D).
- Output (figures): `part3_magnetization/output/fig_part3_magnetization.pdf` (Fig. 6) and `fig_part3_pb.pdf` (Fig. 7).
- Run: `python pb_fit_and_figures.py`

## How to run

The Python scripts need Python 3 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
cd part1_thermometry_and_Tc && python plot_part1_figure.py
cd ../part2_critical_field && python extract_critical_fields.py
python plot_part2_figures.py
cd ../part3_magnetization && python magnetization_analysis.py
python pb_fit_and_figures.py
```

The notebooks are written for Google Colab: open the notebook, upload its input file from `data/fit_inputs/` to `/content/`, and run all cells.
