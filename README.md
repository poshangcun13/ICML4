# A Sharp Bias Threshold for Probability Estimation with One Ground-Truth Audit

This repository reproduces the simulations, finite-sample certificates, visual EEG experiments, controls, and figures in the paper. The estimator combines one independent binary audit with auxiliary reports subject to a uniform bias budget. The EEG tasks supply fixed populations of paired decoder errors. Reporting and sampling are simulated or integrated over these populations.

## Quick start

Use 64-bit CPython 3.10 and a fresh virtual environment. The reference environment uses Python 3.10.20 and the package versions in `requirements.txt`. No GPU or pretrained model is required. Run the following commands from the checkout root.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate on Unix.
python -m pip install -r requirements.txt
python -m pip check
python -B run.py smoke
```

The offline smoke test uses temporary files, synthetic arrays and the two datasets bundled with scikit-learn. It exercises both EEG decoders, direct enumeration, high-precision risk calculations, small optimization and replay problems, the score-law pilot, baseline calibration, sampling, disclosure and mismatch. Assertions are part of the checks. Run without `-O` or `PYTHONOPTIMIZE`.

**For the full study**, obtain the inputs below, then run `python -B run.py all`. The driver sets the BLAS and OpenMP thread counts to one and uses up to five worker processes. Allow space for 26.82 GB of downloaded inputs plus working files. The optimization and Monte Carlo stages are the most expensive.

**For numerical review with the optional companion archive**, start in a separate clean checkout. Place the `numerical_reproduction.zip` supplied with the manuscript outside the repository. The SHA-256 digest must match `ARCHIVE_SHA` in `run.py`. Use the original ZIP without repacking it.

```sh
python -B run.py replay --archive ../numerical_reproduction.zip
```

This route verifies the archive digest and individual numerical inputs, imports only the registered data files and runs the local verification and reporting code. It reconstructs Tables 1–19 and Figures 2–6. It skips raw EEG processing, model fitting, optimization and simulation. Figure 1 has a separate command below. The full study requires no companion archive.

## Inputs

Review the terms of each source before downloading. The repository includes identifiers and checksums only. The download command retrieves the exact subset required for reproduction. It verifies existing files and stops on a mismatch. A repeated invocation reuses completed files.

```sh
python -B run.py fetch
python -B run.py check-data
```

Use `--groups T A O` for the EEG files alone or `--groups images` for the illustration. Keep a custom data store outside the checkout. Supply the same `--raw PATH` to `check-data`, `prepare`, `experiments`, `scheme` or `all`. The path must contain the dataset directories shown below. All relative input arguments are resolved from the invoking directory. The output directories are relative to the checkout.

| Group | Source and version | Required subset |
| --- | --- | --- |
| T | [THINGS-EEG2, NEMAR nm000232 v1.1.1](https://doi.org/10.82901/nemar.nm000232) | 10 people. Training run 01 in session 01 and test runs in sessions 01 and 02. 60 BDF and event files in total. |
| A | [Alljoined-1.6M, NEMAR nm000134 v1.0.2](https://doi.org/10.82901/nemar.nm000134) | 20 people. Events for runs 05 and 06 in sessions 01 and 03, EDF for run 06 only. 120 files. Respect the source's CC BY-NC-ND 4.0 terms. |
| O | [ORHA, OpenNeuro ds005363 v1.0.0](https://doi.org/10.18112/openneuro.ds005363.v1.0.0) | 41 people. BrainVision EEG, headers, markers and events. 164 files. |
| images | [ORHA stimulus archive](https://osf.io/download/3mwje/) · [source study](https://doi.org/10.1016/j.cub.2025.03.062) | Figure 1 reads S26, S62, S57 and S60 directly from the ZIP. |

For manual acquisition, preserve BIDS filenames and directory levels. `configs/files.csv` enumerates all 344 EEG inputs, sizes and checksums. `src/sources.py` defines the versioned download locations and the stimulus checksum. The OpenNeuro mirror is checked against the recorded release manifest. If a mirror changes, use the linked release and check the files locally. Event files with the `git` algorithm use the Git blob header when computing their digest.

```text
raw/
  THINGS-EEG2_NEMAR_v1.1.1/sub-01/ses-01/eeg/...
  Alljoined_NEMAR_v1.0.2/sub-01/ses-01/eeg/...
  ORHA_ds005363/sub-101/ses-01/eeg/...
  ORHA_Stimuli_OSF/stimuli.zip
```

## Running individual stages

```sh
python -B run.py prepare
python -B run.py original
python -B run.py experiments
python -B run.py report
python -B run.py scheme
```

1. `prepare` checks the recordings, selects events, constructs epochs, fits both decoders within each participant and enumerates all ordered query–distractor comparisons. It verifies the two count files against manuscript hashes. It also builds the independent-session THINGS control and records the interrupted-run sensitivity inputs.
2. `original` computes the primary risk panels, participant intervals, crossing simulations, continuous-score checks, split alternatives, robustness analyses and the two-sided classification control. It also checks the coefficient bounds and recomputes 122 MSEs at 52 decimal digits.
3. `experiments` runs the eight study modules below. Select stages with `--only`. For example, `python -B run.py experiments --only E01 E03 E05` runs without recordings. E05 needs E01. E07 requires `prepare` and access to the same raw directory. E08 and E09 use the prepared counts. E02 and E04 run independently.
4. `report` expects complete results from the previous stages. It verifies the saved witnesses, published quantities, participant bootstrap and common-budget comparisons before regenerating the tables and quantitative plots.
5. `scheme` rebuilds Figure 1 from the stimulus archive and drawing code. The diagram illustrates the observation mechanism. Its other panels are schematic.

All calculations use the paper settings. `configs/grid.json` fixes the extended grids, replicates and seed scope. Start in a clean checkout when changing inputs, dependencies or grids. Completed certificates and simulation parts can be reused on an interrupted run with unchanged inputs. Never combine an archive replay with a new experiment run in the same output tree.

**Fonts.** For plotting, install Times New Roman or set `TNR_DIR` to a licensed font directory containing `times.ttf`, `timesbd.ttf`, `timesi.ttf` and `timesbi.ttf`. Fonts are external. Use `--no-plots` with `all`, `report` or `replay` for numerical checks and table generation only. This path needs no stimulus images. The table outputs are LaTeX fragments for the paper. Running the code requires no TeX installation.

## From recordings to evaluation

- **THINGS.** In session 01, training run 01, retain block-2 images shown exactly twice there and absent from other blocks. The first presentation trains the decoder and the second supplies the query. The two sets interleave in time.
- **Alljoined.** Exclude images shown in run 05 of either session. Match the first eligible run-06 training presentations across sessions 01 and 03. Session 01 supplies training. Participants 01–10 enter the main panel and 11–20 form a separate replication.
- **ORHA.** Retain participants 101–121 and 201–222 except 106 and 205, following the paper's waveform-length exclusions. Use stimulus codes 1–64 and split runs 1–4 versus 5–8. The primary parser retains 48 training events preceding the first or a restarted run marker. The sensitivity analysis drops those events and refits the decoders.
- **Features.** Use 17 posterior channels and nine 20 ms bins over [0, 180) ms for THINGS and Alljoined or [560, 740) ms for ORHA. Subtract the instantaneous channel median, then subtract the mean of the first two bins within each trial and channel. Main features use no temporal filtering. The separate THINGS test-session control uses the original third-order 1–30 Hz zero-phase Butterworth filter, robust scaling, clipping at ±6 and 16 trials per class in each of two sessions.
- **Decoding.** Each of two channel subsets contributes 45 features. Center on the training mean and normalize each vector with a norm floor of `1e-10`. Fit normalized class sums for cosine scoring and one-hot ridge regression with penalty 1 and no intercept for the control. The implementation cross-checks every pairwise decision against an independent scikit-learn calculation. Lower class IDs win ties. The test tasks in Table 12 use a stratified 60/40 split, training-only standardization, logistic regression (3,000 iterations maximum), one nearest neighbor and a depth-three decision tree.
- **Risk.** Each query is paired with every incorrect class. With error bits `U,V`, the counts `n00,n01,n10,n11` give `p = n11 / sum(counts)`. The equal-weight report probability is `(1 + 2p)/3`. Normalized risk divides MSE by `p(1-p)`. The audit alone has normalized risk one. E07 compares dependent and independent sampling at matched joint error rates. E08 measures the fraction of the equal-reporting risk reduction recovered by disclosure. E09 constructs different underlying distributions compatible with the same report probability.
- **Inference.** Intervals resample participants within a panel conditional on the fitted decoders. The primary count analysis uses 20,000 draws with seeds 85801–85803 and 85902 for the replication. E07 uses 10,000 paired draws with sorted participant IDs. Aliases are assigned by lexicographic order within each cohort, preserving the resampling streams. The original crossing experiments use seeds 84203, 84211, 84221 and 84223. The row simulation uses 102847 and the classification split uses 1707. The extended experiments use base seed 42 for E04, E07 and E08, with keyed streams in `src/base.py`. The score-law and disclosure simulations use the replicate schedule in `configs/grid.json`. Their output records achieved precision.

## Paper-to-code map

The commands above generate the following outputs. The output column lists file stems under `figures/` (PDF) or `tables/` (LaTeX). The table builders are `scripts/tables.py`, `scripts/budget_tables.py` and `scripts/panel_tables.py`. Plotting uses `scripts/figures.py` for Figures 2–4 (including `scripts/figure3.py` for Figure 3) and `scripts/legacy_figures.py` for Figures 5–6.

| Paper item | Output | Inputs and computation |
| --- | --- | --- |
| Figure 1 | `observation` | `scheme`, `src/observation.py` and four ORHA stimuli |
| Figure 2 | `transition` | Original binary curves in `analysis/strengthen.py` and E04 score laws in `src/laws.py` |
| Figure 3 | `bounds` | E01 and E03, `src/opt.py` and `src/refine.py`. For each target probability, panel c counts settings where the lower bound for C1 or D exceeds the matched B upper bound by more than `t`. The steps use every observed gap above `1e-10`. |
| Figure 4 | `reporting` | E09 mismatch in `src/mismatch.py` and E08 disclosure in `src/recovery.py` |
| Figure 5 | `locations` | Count crossings and row simulations in `analysis/strengthen.py` and `analysis/row_sim.py` |
| Figure 6 | `sensitivity` | Original participant risks, weight perturbations and calibration in `analysis/secondary.py` and `analysis/strengthen.py` |
| Table 1 | `query` | E07 matched query blocks and independent reports, `src/eeg.py` |
| Table 2 | `budget` | E05 common-budget comparisons, `src/baselines.py` |
| Table 3 | `shrinking` | E02 shrinking error rates, `src/low.py` |
| Tables 4–5 | `tasks`, `panels` | `src/prepare.py`, `analysis/controls.py` and `analysis/secondary.py` |
| Table 6 | `nested` | E03 nested constraints and rational enclosures |
| Tables 7–8 | `lawgrid`, `centers` | E04 all ten laws, crossing grids and center estimates |
| Table 9 | `sampling` | E07 alternate sampling schemes and THINGS test-session control |
| Tables 10–11 | `crossings`, `continuous` | Original midpoints and continuous-score simulations, `analysis/strengthen.py` |
| Table 12 | `external` | Digits and wine classifiers and two-sided reporting, `analysis/secondary.py` |
| Tables 13–14 | `fixed`, `moving` | E02 fixed and moving probabilities |
| Tables 15–19 | `base32`, `base64`, `base128`, `base256`, `base1024` | E05 per-size risks, calibrations and feasibility flags |

To redraw Figure 3 alone after generating the E01 and E03 refined tables, run `python -B scripts/figure3.py`. The outputs include `audit/figure3c_curves.csv` for the two step functions per target probability and `audit/figure3c_counts.csv` for C1–C4 and D at `t = 1e-10` across 138 settings.

Two further comparisons in the main text can be checked by filtering `audit/values.csv` by label after `report` or `replay`.

| Label prefix | Calculation |
| --- | --- |
| `Sec. 5.7` | At `n = 16384` and `p = 0.1 / sqrt(n)`, use the E02 fixed budget `b = 0.01`. Divide each estimator's RMSE by `p` and the gate's bias by `p`. Table 3 reports MSE divided by `p(1-p)`. |
| `Sec. 6` | Use the 61 original participant count laws at `n = 1024` (exact curves, `seed = 0`). Compare mean 10–90% transition widths and average the absolute midpoint errors before and after the finite-sample correction. |

The additional text calculations include the split controls in `analysis/secondary.py`, identified intervals in `analysis/identification.py`, the robust lower bound in `analysis/robust.py` and the strict-run and numeric checks in `analysis/precision.py`. E01 reports pointwise bounds. Its optimized upper witnesses are kept separate from implementable baselines. E03 compares certified intervals. Finite bias-grid evaluations are diagnostics.

## Files and verification

| Location | Contents |
| --- | --- |
| `configs/` | Experiment settings, source checksums and reference digests |
| `src/`, `analysis/` | Raw processing, fitting, evaluation, original analyses and extended experiments |
| `scripts/`, `templates/` | Certificate replay, numerical checks, plots and table formatting |
| `tests/` | Offline regression and integration tests |
| `work/`, `data/` | Generated feature arrays, counts, fitted-population summaries, witnesses and simulation parts |
| `audit/` | Generated diagnostics, replay intervals, bootstrap checks and quantity-level comparisons |
| `figures/`, `tables/` | Generated manuscript figures and table fragments |

`scripts/replay.py` verifies primal and dual witnesses without invoking the optimizer. `scripts/check.py` compares the reconstructed intervals with refined bounds and checks the other experiment grids. `scripts/compare_grids.py` distinguishes the two 125-setting grids and their 48 shared settings. `scripts/crosscheck.py` writes the manuscript comparisons to `audit/values.csv`. `scripts/check_budgets.py` recomputes low-rate risks and checks the reported baseline cutoffs and disclosure summaries.

The driver checks all 19 table sources by SHA-256 after newline normalization. It reports figure pixel matches at 144 dpi. Fonts and rasterizer versions can change the pixel comparison across systems. Inspect `audit/figure_matches.json` for Figures 2–6 and the `scheme` output for Figure 1. All generated outputs and data directories are ignored by version control.
